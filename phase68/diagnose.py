"""Exploratory comparisons identified after the primary decision. Never turn these into a new gate."""
from measure import *
from collections import defaultdict
from analysislib import interval


def audit():
    path=HERE/"recorded"
    data=json.loads((path/"summary.json").read_text())
    work=list(map(json.loads,(path/"decisions.jsonl").read_text().splitlines()))
    source=list(map(json.loads,(ROOT/"phase58"/"recorded"/"decisions.jsonl").read_text().splitlines()))
    labels=[r["target"] for r in source]
    chosen=["all","projected","hard","fixed","margin"]
    print(chosen)
    for k in ("short","pre"):
        print(k,[[r[k][a] for a in chosen] for r in data["seeds"]])
    tally=defaultdict(Counter)
    pick=defaultdict(Counter)
    errors=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for seed in SEEDS:
        tables=plans(seed)
        for r in (u for u in work if u["seed"]==seed):
            t=r["step"]
            stage=min(6,t)
            dev=t==7
            target=labels[r["idx"]+(9048 if dev else 0)]
            def hit(v):
                return int(all(x[v]==x[target] for x in tables[stage:stage+2]))
            if dev:
                z={a:hit(r["p"][j]) for j,a in enumerate(ARMS)}
                for b in ("all","margin","random"):
                    d=errors[b][target]
                    d[0]+=z["hard"]-z[b]
                    d[1]+=1
            else:
                for j,a in enumerate(ARMS):
                    tally[t][a]+=hit(r["q"][j])
                    if t and used(r,a):
                        pick[a]["bought"]+=1
                        pick[a]["good"]+=hit(r["q"][j])>hit(r["p"][j])
                        pick[a]["bad"]+=hit(r["q"][j])<hit(r["p"][j])
                tally[t]["n"]+=1
    for b,g in errors.items():
        print("hard vs",b,[round(k*100,2) for k in interval({0:g},680)])
    print("updates",sum(r["learner"] for r in data["cost"]["replays"]))
    for a in chosen:
        print(a,pick[a],[tally[i][a] for i in range(7)])


if __name__=="__main__":
    audit()
