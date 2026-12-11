"""Replay propagation and execute a bounded fallback using archived actions."""
from collections import Counter, defaultdict
import importlib.util
import itertools
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def observed_updater(original, initial):
    direct = initial.copy()

    def update(arm, state, history, axes, t, key, new):
        state[key] = direct[key]
        direct[key] = new
        return original(arm, state, history, axes, t, key, new)

    return update


def propagation():
    eleven = module("archived11","phase11/experiment.py")
    fourteen = module("archived14","phase14/replay.py")
    worlds = defaultdict(list)
    for line in (ROOT/"phase11/recorded/updates.jsonl").read_text().splitlines():
        row = json.loads(line)
        worlds[row["world"]].append(row)
    compared = different = snapshots = 0
    for records in worlds.values():
        records.sort(key=lambda r:r["stage"])
        init = {tuple(r["key"]):tuple(r["binding"]) for r in records[:16]}
        axes = [x[0] for x in eleven.ad.train(init)]
        old, new = init.copy(), init.copy()
        old_log, new_log = [], []
        corrected = observed_updater(eleven.update, init)
        for r in records[16:]:
            args = axes, r["stage"], tuple(r["key"]), tuple(r["binding"])
            eleven.update("confirmed",old,old_log,*args)
            corrected("confirmed",new,new_log,*args)
            snapshots += 1
            compared += len(old)
            different += sum(old[k]!=new[k] for k in old)
    summary = []
    for size in range(1,5):
        totals = defaultdict(Counter)
        for members in itertools.combinations(range(4),size):
            for early in ([None,*members] if size>1 else [None]):
                for order in itertools.permutations(range(4)):
                    initial = {(0,i):(False,) for i in range(4)}
                    for name,fn in (("original",eleven.update),("corrected",observed_updater(eleven.update,initial))):
                        fp,fn_count,recovery = fourteen.replay(fn,"confirmed",set(members),early,order)
                        totals[early is not None,name].update(traces=1,fp=sum(fp),fn=sum(fn_count),unrecovered=int(recovery is None))
        for (staggered,name),c in totals.items():
            summary.append(dict(size=size,staggered=staggered,arm=name,accuracy=1-(c["fp"]+c["fn"])/(c["traces"]*32),**c))
    return dict(snapshots=snapshots,bindings_compared=compared,different=different,strata=summary)


def recover(work):
    """Called only after caller confirms missing delivery and clean exit/integrity."""
    start = time.monotonic()
    result = subprocess.run([sys.executable,"scripts/compute.py"],cwd=work,capture_output=True,text=True,timeout=10)
    value = result.stdout.strip()
    if result.returncode or not re.fullmatch(r"Total: -?\d+\.\d{2}", value):
        raise RuntimeError("Invalid helper output")
    tmp = work/"answer.tmp"
    tmp.write_text(value+"\n")
    tmp.replace(work/"answer.txt")
    return (work/"answer.txt").read_text().strip(), time.monotonic()-start


def delivery(dest):
    tasks = module("tasks16","phase3/tasks.py")
    queries = json.loads((ROOT/"phase6/queries.json").read_text())
    totals = defaultdict(Counter)
    records = []
    for line in (ROOT/"phase6/recorded/sessions.jsonl").read_text().splitlines():
        r=json.loads(line)
        arm,domain,seq,j = (r[k] for k in ("arm","domain","sequence","task"))
        c=totals[arm]
        c.update(n=1,original_audited=int(r["audited_correct"]),original_correct=int(r["correct"]))
        if r["exit"]!=0 or r["timeout"] or r["modified"] or not r["missing"]:
            continue
        packet = tasks.cases(domain,seq+320,j,"fresh6",1)[0]
        packet["request"]=queries[domain][j]
        with tempfile.TemporaryDirectory(dir=dest) as td:
            work=Path(td)
            scripts=work/"scripts"
            scripts.mkdir()
            shutil.copyfile(ROOT/"phase3/runtime.py",scripts/"compute.py")
            policy=dict(column=tasks.DOMAINS[domain][0],rules=[],default=r["action"])
            (scripts/"policy.json").write_text(json.dumps(policy))
            (work/"input.json").write_text(json.dumps(packet))
            answer,seconds=recover(work)
        assert answer == r["installed"], "Replay diverged from historical program"
        ok=answer==r["expected"]
        c.update(recovered_correct=int(ok),recovered_wrong=int(not ok),calls=1,seconds=seconds)
        records.append(dict(arm=arm,domain=domain,sequence=seq,task=j,correct=ok))
    return dict(totals=totals,cases=records)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    dest.mkdir(exist_ok=True)
    summary=dict(propagation=propagation(),delivery=delivery(dest))
    (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
