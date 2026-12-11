"""Export synthetic write and downstream scores, including probe use and paired interval."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys

def read(path):
    return json.loads(path.read_text())

def main(src,dst):
    tasks = read(Path(__file__).with_name("tasks.json"))
    evaluations = [r for p in sorted(src.glob("*/*/scores.json")) for r in read(p)]
    assert len(evaluations)==504
    updates = []
    costs = defaultdict(Counter)
    for path in sorted(src.glob("*/*/*/decision.json")):
        domain,seq,stage,_ = path.relative_to(src).parts
        item = read(path)
        gold = tasks[domain][item["task"]]["action"]
        updates.append(dict(domain=domain,sequence=int(seq),stage=int(stage),task=item["task"],
                            candidate_coverage=gold in item["candidates"],
                            target=gold,chosen=item["choices"],probes=item["probes"]))
        def count(label,usage,seconds=None):
            costs[label].update(calls=1,input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"])
            if seconds is not None:
                costs[label]["seconds"]+=seconds
        count("joint",read(path.parent/"proposal.json")["usage"])
        for usage in read(path.parent/"votes.json")["usage"]:
            count("fields",usage)
        for arm,indices in item["probes"].items():
            for j in indices:
                rec=read(path.parent/f"question-{j}.json")
                count("logical_"+arm,rec["usage"],rec["seconds"])
        for p in path.parent.glob("question-*.json"):
            rec=read(p)
            count("physical_probes",rec["usage"],rec["seconds"])
    assert len(updates)==96
    counts=defaultdict(Counter)
    paired=defaultdict(dict)
    for r in evaluations:
        arm=r["arm"]
        c=counts[arm]
        c[r["moment"]+"_correct"]+=r["correct"]
        if r["moment"]=="final":
            c["older_final_correct"]+=r["correct"] and r["stage"]<4
            c["exact_selected"]+=r["exact_selected"]
            paired[r["domain"],r["sequence"],r["stage"]][arm]=int(r["correct"])
    assert len(paired)==96 and all(len(c)==3 for c in paired.values())
    for u in updates:
        for arm,action in u["chosen"].items():
            counts[arm]["exact_writes"]+=action==u["target"]
    groups=[[mean(paired[d,s,j]["adaptive"]-paired[d,s,j]["random"] for j in range(1,5)) for s in range(80,88)] for d in tasks]
    rng=random.Random(925)
    boot=sorted(mean(v for g in groups for v in rng.choices(g,k=8)) for _ in range(4000))
    routes=[json.loads(line) for line in (src/"calls.jsonl").read_text().splitlines()]
    costs["routing"]=dict(calls=len(routes),**{k:sum(r[k] for r in routes) for k in ("input_tokens","output_tokens")})
    summary=dict(arms=counts,paired=[mean(map(mean,groups)),boot[99],boot[3899]],
                 coverage=sum(r["candidate_coverage"] for r in updates),costs=costs)
    dst.mkdir(exist_ok=True,parents=True)
    (dst/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for name,rows in (("updates",updates),("evaluations",evaluations)):
        (dst/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
