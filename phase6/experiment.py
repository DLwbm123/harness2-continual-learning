"""Paired end-to-end evaluation of two ways of choosing installed actions."""
import importlib.util
import json
import random
import re
import shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
prior = HERE.parent / ("phase5" if (HERE.parent/"phase5").is_dir() else "trial05")
spec = importlib.util.spec_from_file_location("chooser", prior/"experiment.py")
chooser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chooser)
from agent_eval import execute
base = chooser.base
queries = json.loads((HERE/"queries.json").read_text())


def audit(path, installed):
    receipts, unrecognized = [], []
    for line in path.read_text().splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        part = e.get("part", {})
        state = part.get("state", {})
        if e.get("type")!="tool_use" or part.get("tool")!="bash" or state.get("status")!="completed":
            continue
        command = state.get("input", {}).get("command","")
        try:
            args = shlex.split(command)
        except ValueError:
            args = []
        direct = ["python","scripts/compute.py"]
        exact = args==direct or (len(args)==5 and args[0]=="cd" and args[2]=="&&" and args[3:]==direct)
        meta = state.get("metadata",{})
        output = state.get("output","").strip()
        if exact and meta.get("exit")==0 and output==installed:
            receipts.append(output)
        elif "compute.py" in command:
            unrecognized.append({"command":command,"exit":meta.get("exit"),"output":output})
    return receipts, unrecognized


def run(domain,seq,cache):
    bank = []
    for stage in range(1,5):
        update = chooser.updates[domain,seq,stage]
        if update["diag"]["valid"]:
            bank.insert(0,dict(examples=chooser.examples[domain][update["task"]][:4],
                               rule=update["proposal"]["parsed"]))
    actions = [base.empty(domain)["default"]]+[b["rule"]["action"] for b in bank]
    for j in base.ORDERS[seq%4]:
        e = base.cases(domain,seq+320,j,"fresh6",1)[0]
        e["request"] = queries[domain][j]
        semantic,valid = chooser.select(e["request"],bank,cache)
        options = [("semantic",semantic,valid),("lexical",chooser.lexical(e["request"],bank),True)]
        random.Random(f"stage6-{domain}-{seq}-{j}").shuffle(options)
        for arm,index,valid_choice in options:
            folder = base.ROOT/domain/str(seq)/f"{j}-{arm}"
            if (folder/"outcome.json").exists():
                continue
            state = dict(base.empty(domain),default=actions[index])
            result = execute(folder,state,e)
            installed = "Total: "+base.answer(state,e)
            expected = "Total: "+base.objective(domain,j,e)
            receipts,other = audit(folder/"events.jsonl",installed)
            ok = result["answer"]==expected and result["exit"]==0 and not result["modified"]
            result.update(domain=domain,sequence=seq,task=j,arm=arm,selected=index,valid_choice=valid_choice,
                          action=actions[index],installed=installed,expected=expected,correct=ok,
                          receipts=receipts,other_commands=other,audited_correct=bool(ok and result["answer"] in receipts))
            base.save(folder/"outcome.json",result)
    print(domain,seq,flush=True)


if __name__ == "__main__":
    p = base.ROOT/"calls.jsonl"
    cache = {r["prompt"]:r["reply"] for r in map(json.loads,p.read_text().splitlines())} if p.exists() else {}
    for seq in range(80,88):
        for domain in queries:
            run(domain,seq,cache)
        if seq==80:
            rows = [base.get(p) for p in base.ROOT.glob("*/80/*/outcome.json")]
            if len(rows)!=24 or not any(r["receipts"] for r in rows):
                raise RuntimeError("Initial audit did not verify any successful helper execution")
    base.save(base.ROOT/"complete.json",dict(streams=24,sessions=192))
