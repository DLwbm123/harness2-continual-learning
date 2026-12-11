"""Paired world-level analysis with separate seen/unseen and joint-generation controls."""
import json
import random
from collections import Counter
from statistics import mean
from experiment import ARMS,CELLS,REGIMES,base

def main():
    by={};counts=Counter();structures={}
    for regime in REGIMES:
        for seed in range(8):
            p=base.ROOT/regime/str(seed)
            updates=base.get(p/"updates.json")
            schedule=[tuple(u["key"]) for u in updates]
            first={k:schedule.index(k)+1 for k in set(schedule)}
            rows=base.get(p/"metrics.json")
            assert len(rows)==17*16*4 and len(first)==12
            for arm in ARMS:
                lookup={(r["stage"],tuple(r["cell"])):r for r in rows if r["arm"]==arm}
                def acc(t,k):return lookup[t,k]["correct"]/6
                by[regime,seed,arm]=dict(
                    seen=mean(acc(16,k) for k in first),
                    unseen=mean(acc(16,k) for k in CELLS if k not in first),
                    exact_seen=mean(lookup[16,k]["exact"] for k in first),
                    exact_unseen=mean(lookup[16,k]["exact"] for k in CELLS if k not in first),
                    gain=mean(acc(t,k)-acc(t-1,k) for t,k in enumerate(schedule,1)),
                    forgetting=mean(max(acc(t,k) for t in range(start,17))-acc(16,k) for k,start in first.items()))
            counts["updates"]+=len(updates)
            counts["valid"]+=sum(r["valid"] for r in updates)
            counts["exact"]+=sum(r["exact"] for r in updates)
            for stage in range(1,17):
                usage=base.get(p/f"p{stage}.json")["usage"]
                for k in ("prompt_tokens","completion_tokens"):counts[k]+=usage[k]
            structures[f"{regime}/{seed}"]=base.get(p/"structure.json")[-1]
    results={regime:{arm:{k:mean(by[regime,s,arm][k] for s in range(8)) for k in by[regime,0,arm]}
                     for arm in ARMS} for regime in REGIMES}
    groups=[[by[r,s,"residual"]["unseen"]-by[r,s,"nearest"]["unseen"] for s in range(8)] for r in REGIMES[:2]]
    rng=random.Random(917)
    sim=sorted(mean(x for g in groups for x in rng.choices(g,k=len(g))) for _ in range(4000))
    print(json.dumps(dict(regimes=results,primary=[mean(mean(g) for g in groups),sim[99],sim[3899]],
                          acquisition=counts,structure=structures),indent=2))

if __name__=="__main__":main()
