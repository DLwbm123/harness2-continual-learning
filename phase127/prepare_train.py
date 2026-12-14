"""Recover only the training-side state indicators for fixed, previously selected utterances."""
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "runs" / HERE.name
sys.path.insert(0, str(ROOT / "phase114"))
from prepare import read, visible, schema, normalize


def identifier(c):
    return tuple(normalize(u) for _, u in c["turns"])


def materialize():
    OUT.mkdir(exist_ok=True, parents=True)
    stamp = OUT / "start"
    if not stamp.exists():
        stamp.write_text(str(time.time()))
    assert time.time() < float(stamp.read_text()) + 5400
    specs, lookup = schema(read("schema"))
    wanted, held, seen = {}, set(), set()
    for pair, stage in enumerate((125, 123)):
        folder = ROOT / "runs" / f"phase{stage}"
        data = json.loads((folder / "inputs.json").read_text())
        assert data["specs"] == json.loads(json.dumps(specs))
        locs = json.loads((folder / "local_ids.json").read_text())
        for task in locs:
            for i, j, *_ in task:
                held.add((i, j))
        for h, tasks in enumerate(data["groups"]):
            for t, items in enumerate(tasks):
                for d, v in enumerate(items):
                    key = identifier(v)
                    assert key not in seen
                    seen.add(key)
                    if d < 48:
                        wanted[key] = (2*pair+h, t, d, v)
    assert len(wanted) == 1536 and len(held) == 1280 and len(seen) == 2816
    material = {}
    for i in range(1, 128):
        for j, raw in enumerate(read(f"dialogues_{i:03d}")):
            if (i, j) in held:
                continue
            c = visible(raw, specs, lookup)
            if c is None:
                continue
            meta = wanted.pop(identifier(c), None)
            if meta is None:
                continue
            g, t, d, expected = meta
            assert c == expected
            b = specs[c["spec"]]
            y = []
            for step in raw["turns"][:2*len(c["turns"]):2]:
                frames = [f for f in step["frames"] if f["service"] == b["service"]]
                assert len(frames) <= 1
                fields = frames[0]["state"]["slot_values"] if frames else {}
                y.append([bool(fields.get(field)) for field, _ in b["fields"]])
            material[g,t,d] = (c["spec"], np.asarray(y, dtype=bool))
    assert not wanted and len(material) == 1536
    audit = []
    for g in range(4):
        counts = {}
        for role, begin, end in (("fit",0,32), ("probe",32,48)):
            xyz, ys = [], []
            missing = falls = 0
            for t in range(8):
                for d in range(begin, end):
                    spec, y = material[g,t,d]
                    missing += int((~y.any(axis=0)).sum())
                    falls += int((y[:-1] & ~y[1:]).sum())
                    xyz.extend((g%2,t,d,i,j,spec) for i in range(len(y)) for j in range(y.shape[1]))
                    ys.extend(y.ravel())
            a = np.asarray(xyz, dtype=np.int32)
            assert a[:,2].min()==begin and a[:,2].max()==end-1
            np.savez_compressed(OUT / f"{role}{g}.npz", rows=a, state=np.asarray(ys,bool))
            counts[role] = dict(dialogues=8*(end-begin), observations=len(ys),
                                unobserved_fields=missing, reversals=falls)
        print(g, counts)
        audit.append(counts)
    (OUT / "audit_train.json").write_text(json.dumps(audit, indent=2)+"\n")


if __name__ == "__main__":
    materialize()
