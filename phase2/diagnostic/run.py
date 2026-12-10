"""Blinded selection under two different requests with identical candidate behavior."""
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
CANDIDATES = {"base": EVIDENCE / "harness", "dom1": EVIDENCE / "pool/dom1/harness"}
P = json.loads((HERE/"protocol.json").read_text())
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=False)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ledger(amounts):
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(["amount"])
    writer.writerows([a] for a in amounts)
    return text.getvalue()


def execute(harness, amounts):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"ledger.csv"
        path.write_text(ledger(amounts))
        return subprocess.check_output([sys.executable, str(harness/"scripts/summarize.py"), str(path)], text=True).strip()


def make_prompt(task, order):
    parts = ["Select the complete harness which best satisfies this request. "
             "Use only the visible inputs, code, and observed outputs. Give a brief reason and end with exactly one line ADOPT A or ADOPT B.",
             P["requests"][task], "ledger.csv", ledger(P["learning_amounts"])]
    for label, name in zip("AB", order):
        root = CANDIDATES[name]
        parts.extend([f"Candidate {label}", (root/"systemprompt.md").read_text(),
                      (root/"scripts/summarize.py").read_text(),
                      "Observed helper output: "+ execute(root, P["learning_amounts"])])
    return "\n\n".join(parts)


records = []
for block in range(4):
    order = ["base","dom1"] if block % 2 == 0 else ["dom1","base"]
    tasks = ["net","incoming"] if block in (0,3) else ["incoming","net"]
    for task in tasks:
        dest = OUT / f"{block+1}-{task}"
        dest.mkdir()
        prompt = make_prompt(task,order)
        (dest/"prompt.txt").write_text(prompt)
        payload = {"model":"worker","messages":[{"role":"user","content":prompt}],
                   "temperature":0.4,"top_p":0.95,"max_tokens":512}
        request = urllib.request.Request("http://127.0.0.1:18741/v1/chat/completions",
                  data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
        with opener.open(request,timeout=120) as response:
            raw=json.load(response)
        reply = raw["choices"][0]["message"]["content"].strip()
        (dest/"reply.txt").write_text(reply)
        choice = re.fullmatch("ADOPT ([AB])",reply.splitlines()[-1] if reply else "")
        selected = order["AB".index(choice[1])] if choice else "base"
        shutil.copytree(CANDIDATES[selected],dest/"persisted")
        records.append(dict(block=block+1,task=task,order=order,valid=choice is not None,
                            selected=selected,finish=raw["choices"][0]["finish_reason"]))
for row in records:
    outputs=[]
    root=OUT/f"{row['block']}-{row['task']}"/"persisted"
    for amounts in P["holdout_amounts"]:
        values=list(map(Decimal,amounts))
        expected=sum((v for v in values if row["task"]=="net" or v>0),Decimal(0))
        answer=execute(root,amounts)
        outputs.append({"answer":answer,"expected":f"Total: {expected:.2f}","correct":answer==f"Total: {expected:.2f}"})
    row["replays"]=outputs
(OUT/"scores.json").write_text(json.dumps(records,indent=2)+"\n")
print([(r["task"],r["selected"],r["valid"]) for r in records],flush=True)
