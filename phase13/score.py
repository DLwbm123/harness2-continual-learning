"""Score executable net-amount deliverables after each online reader revision."""
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

STREAM = [(53, 2), (54, 4), (52, 7), (53, 8)]
TRANSFER = [(54, 8), (52, 2)]
KEYS = {"amount", "currency", "direction", "status"}
PATH = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:/@?[A-Za-z][A-Za-z0-9]*)*")


def valid(obj):
    return (isinstance(obj, dict) and set(obj) == KEYS and
            all(isinstance(path, str) and PATH.fullmatch(path) for path in obj.values()))


def extract(node, path):
    path, attr, name = path.partition("/@")
    field = node.find(path)
    if field is not None:
        return field.get(name) if attr else field.text


def execute(document, readers):
    root = ET.fromstring(document)
    for node in root.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    entries = root.findall(".//Ntry")
    if not entries:
        return {}, 0
    for rank, reader in enumerate(readers):
        totals = {}
        for node in entries:
            values = {k:extract(node, p) for k, p in reader.items()}
            if any(v is None for v in values.values()):
                break
            try:
                amount = Decimal(values["amount"])
            except InvalidOperation:
                break
            c, d, s = values["currency"], values["direction"], values["status"]
            if not amount.is_finite() or not re.fullmatch("[A-Z]{3}", c) or d not in ("CRDT", "DBIT") or s not in ("BOOK", "PDNG", "INFO"):
                break
            if s == "BOOK":
                totals[c] = totals.get(c, 0) + (amount if d == "CRDT" else -amount)
        else:
            return totals, rank
    return None, None


def generated(family, version, case):
    rng = random.Random(f"heldout13/{family}/{version}/{case}")
    ns = f"urn:iso:std:iso:20022:tech:xsd:camt.{family:03}.001.{version:02}"
    doc = ET.Element("Document", xmlns=ns)
    groups = {52:("BkToCstmrAcctRpt", "Rpt"),53:("BkToCstmrStmt", "Stmt"),54:("BkToCstmrDbtCdtNtfctn","Ntfctn")}
    outer, inner = groups[family]
    group = ET.SubElement(ET.SubElement(doc,outer),inner)
    totals = {}
    for index in range(9):
        amount = Decimal(rng.randint(1, 99999)).scaleb(-2)
        ccy = ("EUR","USD")[index % 2]
        sign = ("DBIT","CRDT","CRDT")[index % 3]
        booked = index % 4 != 3
        if booked:
            totals[ccy] = totals.get(ccy, 0) + (amount if sign == "CRDT" else -amount)
        entry = ET.SubElement(group,"Ntry")
        ET.SubElement(entry,"Amt",Ccy=ccy).text = str(amount)
        ET.SubElement(entry,"CdtDbtInd").text = sign
        st = ET.SubElement(entry,"Sts")
        if version >= 7:
            st = ET.SubElement(st,"Cd")
        st.text = "BOOK" if booked else "PDNG"
        ET.SubElement(entry,"AcctSvcrRef").text = str(rng.randrange(100000))
    return ET.tostring(doc, encoding="unicode"), totals


def main(root, fixtures, destination):
    root, dest = Path(root), Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    public = json.loads(Path(fixtures).read_text())
    totals = Counter()
    proposals, scores = [], []
    for seed in range(3):
        history = []
        first = []
        for step, current in enumerate(STREAM):
            raw = json.loads((root/f"{seed}-{step}.json").read_text())
            proposal = raw["parsed"]
            proposals.append(dict(seed=seed,step=step,proposal=proposal,usage=raw["usage"]))
            if valid(proposal):
                history = [proposal] + [r for r in history if r != proposal]
                first = first or [proposal]
            methods = dict(frozen=first, latest=history[:1], fallback=history)
            for arm, readers in methods.items():
                for group, formats in (("current",[current]), ("old",STREAM[:step]), ("transfer",TRANSFER)):
                    for family, version in formats:
                        for case in range(6):
                            xml, gold = generated(family,version,case)
                            result, rank = execute(xml, readers)
                            scores.append(dict(seed=seed,step=step,arm=arm,group=group,format=[family,version],
                                               case=case,ok=result==gold,rank=rank))
                for item in public:
                    gold = {c:Decimal(v) for c,v in item["expected"].items()}
                    result, rank = execute(item["xml"], readers)
                    scores.append(dict(seed=seed,step=step,arm=arm,group="public",case=item["name"],ok=result==gold,rank=rank))
    for r in scores:
        if r["step"] == 3:
            key = (r["arm"],r["group"])
            totals[key,"n"]+=1
            totals[key,"correct"]+=r["ok"]
            totals[key,"fallback"]+=r["rank"] is not None and r["rank"]>0
    for filename,data in (("scores",scores),("proposals",proposals)):
        (dest/(filename+".jsonl")).write_text("".join(json.dumps(x,separators=(",",":"))+"\n" for x in data))
    print(json.dumps({"/".join(key):{metric:totals[key,metric] for metric in ("n","correct","fallback")}
                      for key in sorted({key for key,_ in totals})},indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
