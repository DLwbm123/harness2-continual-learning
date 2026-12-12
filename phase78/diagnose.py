"""Post-hoc paired changes on first arrival and retention of the identical service probes."""
from spec78 import HERE,stage,ARMS
from assess import keyrecord
from collections import Counter,defaultdict
import json


def compare():
    source=stage(71)/"recorded"/"decisions.jsonl"
    targets=list(map(json.loads,source.read_text().splitlines()))
    tr,dv=targets[:5477],targets[5477:]
    rows=map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines())
    group=defaultdict(Counter)
    retention=defaultdict(Counter)
    timing=Counter()
    fields=defaultdict(Counter)
    initial={}
    for row in rows:
        phase,i=row[:2]
        arrival=phase.startswith("arrival")
        ref=(tr if arrival else dv)[i]
        entry=keyrecord(row,ref)
        g=entry["site"]
        ok={k:d["all"] for k,d in entry["outputs"].items()}
        if arrival:
            if phase=="arrival0":
                continue
            group[g].update(n=1,**ok)
            for k in range(ref["n"]):
                def first(seq):
                    return next((j for j,v in enumerate(seq) if (v>>k)&1),99)
                goal=first(ref["truth"])
                field=fields[g,ref["n"],k]
                field["n"]+=1
                for j,arm in enumerate(ARMS):
                    pos=first([turn[j] for turn in row[2]])
                    field[arm+"_late"]+=int(pos>goal)
                    field[arm+"_early"]+=int(pos<goal)
            columns=[row[2][j][ARMS.index("pooled")] for j in range(entry["turns"])]
            known=0
            for t,(item,y) in enumerate(zip(columns,ref["truth"],strict=True)):
                known|=item
                if known!=y:
                    extra=(known&~y)!=0
                    missed=(y&~known)!=0
                    position="first" if t==0 else "later"
                    reason="both" if extra and missed else "early" if extra else "late"
                    timing[position+"_"+reason]+=1
                    break
        elif phase.startswith("dev"):
            initial[i]=ok
        else:
            prior=initial[i]
            retention[g].update(n=1,then=prior["pooled"],now=ok["pooled"],
                   gained=int(prior["pooled"]<ok["pooled"]),lost=int(prior["pooled"]>ok["pooled"]),
                   kept=int(prior["pooled"] and ok["pooled"]))
    assert sum(timing.values())==sum(q["n"]-q["pooled"] for q in group.values())
    assert set(group).issubset({r["service"] for r in tr})
    return group,retention,timing,fields


if __name__=="__main__":
    group,retention,timing,fields=compare()
    for a in ("long","given","asked","early","restore"):
        delta=[v["pooled"]-v[a] for v in group.values()]
        print(a,len(delta),sum(i>0 for i in delta),sum(i==0 for i in delta),sum(i<0 for i in delta),
              sum(delta),min(delta),max(delta))
    print(timing)
    for (g,n,k),r in fields.items():
        if g==8:
            print(g,n,k,r)
    print(sum(retention.values(),Counter()))
    print(sorted((v["now"]-v["then"],s,v["n"]) for s,v in retention.items()))
