"""Replay versioned CAMT entry readers using the frozen PyPI wheel as data."""
import ast
import itertools
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

FAMILIES = (52, 53, 54)
CONCEPTS = ("Amt", "Amt/@Ccy", "CdtDbtInd", "Sts", "BookgDt/Dt", "ValDt/Dt", "NtryRef", "AcctSvcrRef")


def schema(archive, family, version):
    module = f"camt_{family:03}_001_{version:02}"
    code = archive.read(f"pyiso20022/camt/{module}/{module}.py")
    classes = {}
    for cls in ast.parse(code).body:
        if not isinstance(cls, ast.ClassDef):
            continue
        fields = {}
        for node in cls.body:
            if not isinstance(node, ast.AnnAssign) or not isinstance(node.value, ast.Call):
                continue
            metadata = next((k.value for k in node.value.keywords if k.arg == "metadata"), None)
            meta = {k.value: v.value for k, v in zip(metadata.keys, metadata.values)
                    if isinstance(v, ast.Constant)} if isinstance(metadata, ast.Dict) else {}
            tag = meta.get("name", node.target.id)
            if meta.get("type") == "Attribute":
                tag = "@" + tag
            fields[tag] = [v.id for v in ast.walk(node.annotation) if isinstance(v, ast.Name)]
        classes[cls.name] = fields
    parents = [fields for name, fields in classes.items() if "Ntry" in fields and
               name.startswith(("AccountReport", "AccountStatement", "AccountNotification"))]
    assert len(parents) == 1, (module, len(parents))
    entry, = [n for n in parents[0]["Ntry"] if n in classes]

    def target(path):
        current = entry
        for tag in path.split("/"):
            names = classes.get(current, {}).get(tag)
            if names is None:
                return None
            current = next((n for n in names if n in classes), "scalar")
        return current

    bindings = {}
    for concept in CONCEPTS:
        path = concept
        if concept == "Sts" and target("Sts/Cd") is not None:
            path = "Sts/Cd"
        typ = target(path)
        assert typ is None or not classes.get(typ) or path == "Amt", (module, path, typ)
        bindings[concept] = path if typ is not None else None
    return bindings


def read_probe(expected, reader):
    root = ET.Element("Ntry")
    node = root
    for tag in expected.split("/"):
        if tag.startswith("@"):
            node.set(tag[1:], "sentinel")
        else:
            node = ET.SubElement(node, tag)
    if "@" not in expected:
        node.text = "sentinel"
    if reader is None:
        return False
    path, attr, name = reader.partition("/@")
    found = root.find(path)
    return found is not None and (found.get(name) if attr else found.text) == "sentinel"


def replay(schemas, order, arm):
    state = {f: schemas[1, f].copy() for f in FAMILIES}
    history = {c: [] for c in CONCEPTS}
    step = 0
    rows = []
    for version in range(2, 13):
        for index, family in enumerate(order):
            step += 1
            current = schemas[version, family]
            counts = Counter()
            for concept, new in current.items():
                old = state[family][concept]
                observations = history[concept]
                eligible = [(f, x, y) for t, f, x, y in observations if step - t <= 6]
                confirmed = any(f != family and x == old and y == new and
                                all(item[2] == new for item in eligible[i+1:])
                                for i, (f, x, y) in enumerate(eligible))
                if old != new and (arm == "immediate" or (arm == "confirmed" and confirmed)):
                    for other in FAMILIES:
                        if other != family and state[other][concept] == old:
                            state[other][concept] = new
                            counts["writes"] += 1
                            counts["damaged"] += old == schemas[version, other][concept]
                state[family][concept] = new
                observations.append((step, family, old, new))
            for unseen in order[index+1:]:
                for c, expected in schemas[version, unseen].items():
                    reader = state[unseen][c]
                    if expected is None:
                        counts["absent"] += 1
                        counts["stale"] += reader is not None
                    else:
                        counts["available"] += 1
                        counts["success"] += read_probe(expected, reader)
            rows.append(dict(order=order, arm=arm, version=version, family=family, counts=dict(counts)))
    return rows


def main(wheel, output):
    with zipfile.ZipFile(wheel) as archive:
        schemas = {(v, f): schema(archive, f, v) for v in range(1, 13) for f in FAMILIES}
    changes = [dict(version=v, family=f, field=c, old=schemas[v-1, f][c], new=new)
               for (v, f), fields in schemas.items() if v > 1 for c, new in fields.items()
               if new != schemas[v-1, f][c]]
    rows = []
    totals = {}
    for arm in ("point", "immediate", "confirmed"):
        counts = Counter()
        for order in itertools.permutations(FAMILIES):
            for row in replay(schemas, order, arm):
                rows.append(row)
                counts.update(row["counts"])
        totals[arm] = dict(counts)
    Path(output).write_text(json.dumps(dict(changes=changes, totals=totals, steps=rows), separators=(",", ":")))
    print(json.dumps(dict(changes=changes, totals=totals)))


if __name__ == "__main__":
    main(*sys.argv[1:])
