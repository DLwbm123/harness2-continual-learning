"""Report world-paired accuracy and collateral regressions under frozen changes."""
import json
import random
from collections import Counter,defaultdict
from statistics import mean
from experiment import ARMS,base

def main():
    data=defaultdict(lambda:defaultdict(Counter)); usage=Counter()
    for seed in range(24):
        p=base.ROOT/str(seed); updates=base.get(p/"updates.json")
        assert len(updates)==32
        for u in updates:
            usage["valid"]+=u["binding"] is not None
            usage["exact"]+=u["exact"];usage["requests"]+=1
            tokens=base.get(p/f"p{u['stage']}.json")["usage"]
            for k in ("prompt_tokens","completion_tokens"):usage[k]+=tokens[k]
        rows=base.get(p/"metrics.json")
        assert len(rows)==48
        for r in rows:
            for regime in ("all",r["kind"]):
                c=data[seed,regime][r["arm"]]
                c["propagated_slots"]+=r["writes"]
                for v in r["cells"]:
                    for group in ("all","affected" if v["affected"] else "stable",
                                  "revisited" if v["revisited"] else "not_revisited"):
                        c[group+"_hits"]+=v["correct"];c[group+"_n"]+=6
                    c["exact"]+=v["exact"];c["cells"]+=1
                    if not v["current"]:
                        c["other_fixed"]+=v["fixed"];c["other_damaged"]+=v["damaged"]
    def rate(s,kind,a):
        c=data[s,kind][a];return c["all_hits"]/c["all_n"]
    stats={}
    for kind in ("all","local","shared"):
        stats[kind]={}
        for a in ARMS:
            total=sum((data[s,kind][a] for s in range(24)),Counter())
            stats[kind][a]={g:total[g+"_hits"]/total[g+"_n"] for g in ("all","affected","stable","revisited","not_revisited")}
            stats[kind][a].update(exact=total["exact"]/total["cells"],
                                  propagated_slots=total["propagated_slots"],other_fixed=total["other_fixed"],
                                  other_damaged=total["other_damaged"])
    comparisons={}
    for ref in ("point","immediate"):
        groups=[[rate(s,"all","confirmed")-rate(s,"all",ref) for s in range(parity,24,2)] for parity in (0,1)]
        rng=random.Random(917)
        boot=sorted(mean(x for g in groups for x in rng.choices(g,k=len(g))) for _ in range(4000))
        comparisons[ref]=[mean(mean(g) for g in groups),boot[99],boot[3899]]
    print(json.dumps(dict(stats=stats,paired=comparisons,acquisition=usage),indent=2))

if __name__=="__main__":main()
