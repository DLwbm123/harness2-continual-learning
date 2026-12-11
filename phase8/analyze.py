"""Offline-only scoring of installed actions and language-model witnesses."""
from collections import Counter, defaultdict
import json
import random
from statistics import mean
from experiment import base, chooser, pool_for, direction

def main():
    counts=defaultdict(Counter)
    scores=defaultdict(list)
    for d in chooser.examples:
        for seq in range(80,88):
            for stage in range(1,5):
                entry=base.get(base.ROOT/d/str(seq)/f"s{stage}.json")
                j=entry["task"]
                held=base.cases(d,seq+760,j,"blind8",16)
                if not entry.get("skipped"):
                    opts=entry["options"]
                    pool=pool_for(base.cases(d,seq,j,"adapt",4),d,opts,random.Random(f"witness-v1/{d}/{seq}/{stage}"))
                    success=[all(base.answer(dict(base.empty(d),default=a),e)==base.objective(d,j,e) for e in held) for a in opts]
                for a in ("original","description","random","adaptive"):
                    c=counts[a]
                    c["updates"]+=1
                    if entry.get("skipped"):
                        scores[a,d,seq].append(False)
                        continue
                    info=entry["arms"][a]
                    i=info["index"]
                    passed=success[i]
                    scores[a,d,seq].append(passed)
                    c["installed"]+=1
                    c["success"]+=passed
                    c["exact"]+=opts[i]==base.target(d,j)
                    if a not in ("adaptive","random"): continue
                    ref=entry["arms"]["description"]["index"]
                    c[info["reason"]]+=1
                    c["changed"]+=ref!=i
                    c["fixed"]+=passed and not success[ref]
                    c["damaged"]+=success[ref] and not passed
                    c["early_stop"]+=len(info["probes"])<4
                    for witness in info["probes"]:
                        p=pool[witness["probe"]]
                        truth=[base.objective(d,j,dict(rows=p[k])) for k in ("before","after")]
                        c["witnesses"]+=1
                        c["correct_direction"]+=direction(*truth)==witness["prediction"]
    comparisons={}
    for a in ("original","description","random"):
        groups=[[mean(scores["adaptive",d,s])-mean(scores[a,d,s]) for s in range(80,88)] for d in sorted(chooser.examples)]
        rng=random.Random(917)
        sim=sorted(mean(x for g in groups for x in rng.choices(g,k=len(g))) for _ in range(4000))
        comparisons[a]=[mean(mean(g) for g in groups),sim[99],sim[3899]]
    usage=defaultdict(Counter)
    for line in (base.ROOT/"calls.jsonl").read_text().splitlines():
        r=json.loads(line)
        u=usage["prior" if r["prompt"].startswith("Select the action") else "witness"]
        u["requests"]+=1
        for k in ("prompt_tokens","completion_tokens"):
            u[k]+=r["usage"][k]
    print(json.dumps(dict(counts=counts,paired=comparisons,unique_usage=usage),indent=2))

if __name__=="__main__":
    main()
