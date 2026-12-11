"""Post hoc reconstruction of target survival and fixed-router replay. Never edits a candidate."""
import json
import random
import sys
from collections import Counter
from pathlib import Path
from experiment import base, chooser, direction, pool_for

def main():
    root=base.ROOT
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=True,parents=True)
    counts={a:Counter() for a in ("adaptive","random")}
    prior_letters=Counter()
    stages={}
    with (out/"entries.jsonl").open("w") as f:
        for d in chooser.examples:
            for seq in range(80,88):
                for stage in range(1,5):
                    e=base.get(root/d/str(seq)/f"s{stage}.json")
                    print(json.dumps(dict(domain=d,sequence=seq,stage=stage,**e),separators=(",",":")),file=f)
                    stages[d,seq,stage]=e
                    if e.get("skipped"): continue
                    opts=e["options"]
                    j=e["task"]
                    target=base.target(d,j)
                    prior=e["arms"]["description"]["index"]
                    prior_letters[chr(65+prior)]+=1
                    pool=pool_for(base.cases(d,seq,j,"adapt",4),d,opts,random.Random(f"witness-v1/{d}/{seq}/{stage}"))
                    test=base.cases(d,seq+760,j,"blind8",16)
                    passes=[all(base.answer(dict(base.empty(d),default=a),q)==base.objective(d,j,q) for q in test) for a in opts]
                    for arm,c in counts.items():
                        info=e["arms"][arm]
                        left=list(range(len(opts)))
                        for w in info["probes"]:
                            p=pool[w["probe"]]
                            truth=direction(*(base.objective(d,j,dict(rows=p[k])) for k in ("before","after")))
                            c["actual_"+truth]+=1
                            if truth==w["prediction"]: c["correct_"+truth]+=1
                            left=[i for i in left if p["directions"][i]==w["prediction"]]
                            assert len(left)==w["remaining"]
                        c["empty" if not left else "unique" if len(left)==1 else "multiple"]+=1
                        c["target_in_pool"]+=target in opts
                        c["target_survived"]+=any(opts[i]==target for i in left)
                        c["functional_in_pool"]+=any(passes)
                        c["functional_survived"]+=any(passes[i] for i in left)
                        c["unique_passes"]+=len(left)==1 and passes[left[0]]
                        after=info["index"]
                        c["both_correct"]+=passes[prior] and passes[after]
                        c["both_wrong"]+=not passes[prior] and not passes[after]
    replay=Counter()
    fixture=Path(sys.argv[3])
    for l in fixture.open():
        r=json.loads(l)
        if r["arm"]!="original" or r["stage"]!=4: continue
        d,s,t,j=r["domain"],r["sequence"],r["stage"],r["task"]
        entries=[stages[d,s,k] for k in range(t,0,-1) if not stages[d,s,k].get("skipped")]
        event=base.cases(d,s+500,j,"fresh7",2)[r["phrase"]]
        for a in ("original","description","random","adaptive"):
            action=base.empty(d)["default"]
            if r["index"]:
                e=entries[r["index"]-1];action=e["options"][e["arms"][a]["index"]]
            ok=base.answer(dict(base.empty(d),default=action),event)==base.objective(d,j,event)
            if a=="original": assert ok==r["correct"]
            replay[a]+=ok
        replay["queries"]+=1
    result=dict(prior_options=prior_letters,screen=counts,frozen_phase7_router_replay=replay)
    (out/"audit.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__": main()
