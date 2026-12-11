"""Evaluate signed line amounts against separately read upstream test expectations."""
import ast
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import re
import sys
from urllib.request import urlopen
from xml.etree import ElementTree as ET

BASE = ("https://raw.githubusercontent.com/OCA/bank-statement-import/"
        "c688df7e66a28e58edef0177b12d044d6286cfc9/account_statement_import_camt/tests/samples/")
FILES = ("camt053", "camt053-txdtls", "camt054", "camt053-no-ntry")
HEADER = ("Amt", "CdtDbtInd")


def cases():
    if not os.environ.get("HTTPS_PROXY") or os.getenv("NO_PROXY") or os.getenv("no_proxy"):
        raise SystemExit("Set HTTPS_PROXY with empty NO_PROXY for the pinned source")
    for name in FILES:
        with urlopen(BASE+"test-"+name,timeout=25) as reply:
            root = ET.parse(reply).getroot()
        version = int(root.tag.split("}")[0].split(".")[-1])
        for elem in root.iter():
            elem.tag = elem.tag.rsplit("}",1)[-1]
        with urlopen(BASE+"golden-"+name+".pydata",timeout=25) as reply:
            statements = ast.literal_eval(reply.read().decode().strip())[2]
        gold = sorted(Decimal(str(tx["amount"])) for stmt in statements for tx in stmt["transactions"])
        yield name,version,root.findall(".//Ntry"),gold


def binding(proposal):
    if not isinstance(proposal,dict) or set(proposal)!={"amount","direction"}:
        return None
    paths = proposal["amount"],proposal["direction"]
    if all(isinstance(p,str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9]*(/[A-Za-z][A-Za-z0-9]*)*",p) for p in paths):
        return paths


def values(entries, reader):
    result = []
    for entry in entries:
        nodes = [entry] if reader is None else entry.findall("./NtryDtls/TxDtls")
        if not nodes:
            return None
        amount, direction = HEADER if reader is None else reader
        for node in nodes:
            sign = entry.findtext("CdtDbtInd") if direction=="PARENT" else node.findtext(direction)
            val = node.findtext(amount)
            if val is None or sign not in ("CRDT","DBIT"):
                return None
            try:
                d = Decimal(val)
            except InvalidOperation:
                return None
            result.append(d if sign=="CRDT" else -d)
    return sorted(result)


def select(arm, registry, visible, entries):
    if not registry or arm=="initial":
        return None,0
    latest = next(reversed(registry.values()))
    if arm=="latest":
        return latest,0
    if visible is not None:
        return registry.get(visible),0
    if arm=="version" or len(set(registry.values()))<2 or not entries:
        return latest,0
    def coverage(reader):
        amount, direction = reader
        return sum(node.find(amount) is not None and
                   (entry.find("CdtDbtInd") if direction=="PARENT" else node.find(direction)) is not None
                   for entry in entries for node in entry.findall("./NtryDtls/TxDtls"))
    return max(reversed(registry.values()),key=coverage),1


def main(directory, output):
    data = list(cases())
    records, proposals = [],[]
    for seed in range(3):
        registry = {}
        for stage in (0,2,4):
            if stage:
                raw = json.loads((Path(directory)/f"{seed}-{stage}.json").read_text())
                reader = binding(raw["parsed"])
                proposals.append(dict(seed=seed,version=stage,reader=reader,usage=raw["usage"]))
                if reader:
                    registry[stage]=reader
            for name,v,entries,gold in data:
                for tags in ("visible","masked"):
                    for arm in ("initial","latest","version","inspect"):
                        reader,n = select(arm,registry,v if tags=="visible" else None,entries)
                        pred = values(entries,reader)
                        records.append(dict(seed=seed,stage=stage,file=name,tags=tags,arm=arm,checks=n,
                                            exact=pred==gold,net=pred is not None and sum(pred)==sum(gold)))
    Path(output).write_text(json.dumps(dict(proposals=proposals,records=records),separators=(",",":")))


if __name__ == "__main__":
    main(*sys.argv[1:])
