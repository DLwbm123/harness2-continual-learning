"""Prospective paired execution and runtime fallback."""
import importlib.util
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
local=(HERE.parent/"phase6").is_dir()
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

six=load("delivery6",HERE.parent/("phase6" if local else "trial06")/"experiment.py")
session=load("new_session",HERE.parent/"phase3/agent_eval.py" if local else HERE/"agent_eval.py")
repair=load("repair",HERE.parent/"phase16/replay.py" if local else HERE/"repair.py")
base=six.base
queries=json.loads((HERE/"queries.json").read_text())


def combine(work):
    directory=work/"scripts"
    (directory/"compute.py").rename(directory/"core.py")
    shutil.copyfile(HERE/"atomic_helper.py",directory/"compute.py")
    (work/"AGENTS.md").write_text("Use the installed program to answer the request. Run python scripts/compute.py. It writes its output to answer.txt atomically and prints it. Do not edit the installed program or inputs.")


def finish(work,result):
    result.update(runtime_answer=None,runtime_attempt=False,runtime_seconds=0)
    if result["exit"] or result["modified"] or os.path.lexists(work/"answer.txt"):
        return
    result["runtime_attempt"]=True
    start=time.monotonic()
    try:
        result["runtime_answer"],_=repair.recover(work)
    except (RuntimeError,OSError,subprocess.TimeoutExpired) as err:
        result["runtime_error"]=type(err).__name__
    result["runtime_seconds"]=time.monotonic()-start


def main():
    calls=base.ROOT/"calls.jsonl"
    cache={r["prompt"]:r["reply"] for r in map(json.loads,calls.read_text().splitlines())} if calls.exists() else {}
    for seq in range(80,88):
        for domain,requests in queries.items():
            bank=[]
            for stage in range(1,5):
                u=six.chooser.updates[domain,seq,stage]
                if u["diag"]["valid"]:
                    bank.insert(0,dict(examples=six.chooser.examples[domain][u["task"]][:4],rule=u["proposal"]["parsed"]))
            actions=[base.empty(domain)["default"]]+[item["rule"]["action"] for item in bank]
            for j in base.ORDERS[seq%4]:
                packet=base.cases(domain,seq+1700,j,"fresh17",1)[0]
                packet["request"]=requests[j]
                index,valid=six.chooser.select(requests[j],bank,cache)
                state=dict(base.empty(domain),default=actions[index])
                arms=["standard","combined"]
                random.Random(f"17/{domain}/{seq}/{j}").shuffle(arms)
                for arm in arms:
                    folder=base.ROOT/domain/str(seq)/f"{j}-{arm}"
                    path=folder/"outcome.json"
                    if path.exists():
                        continue
                    start=time.monotonic()
                    result=session.execute(folder,state,packet,prepare=combine if arm=="combined" else None,finish=finish)
                    installed="Total: "+base.answer(state,packet)
                    expected="Total: "+base.objective(domain,j,packet)
                    receipts,_=six.audit(folder/"events.jsonl",installed)
                    result.update(domain=domain,sequence=seq,task=j,arm=arm,action=actions[index],
                                  valid_choice=valid,installed=installed,expected=expected,receipts=receipts,
                                  seconds=time.monotonic()-start)
                    base.save(path,result)
            print("completed", domain,seq,flush=True)
        if seq==80 and not any(base.get(p)["receipts"] for p in base.ROOT.glob("*/80/*/outcome.json")):
            raise RuntimeError("Initial paired sessions produced no direct receipts")
    base.save(base.ROOT/"complete.json",dict(pairs=96,sessions=192))

if __name__=="__main__":
    main()
