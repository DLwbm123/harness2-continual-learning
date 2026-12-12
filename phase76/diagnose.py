"""After-exit counts by visit, mixture origin and support for the global prediction.
Use cohort labels only to report where the errors occur, never as part of a selector."""
from spec76 import HERE,SEEDS,WORLDS,ARMS
from prepare import labels,make
from collections import Counter,defaultdict
import json


def inspect():
    src=HERE/"recorded"
    study=json.loads((src/"summary.json").read_text())
    y=labels()
    rows=map(json.loads,(src/"decisions.jsonl").read_text().splitlines())
    out={}
    for k,w in enumerate(WORLDS):
        totals=defaultdict(Counter)
        for seed in SEEDS:
            blocks,main,groups,tables=make(y,seed,w)
            frozen=defaultdict(Counter)
            logs=study["cost"]["updates"][k*len(SEEDS)+SEEDS.index(seed)]
            for t,(b,log) in enumerate(zip(blocks,logs,strict=True)):
                before,after=tables[t:t+2]
                hist=Counter()
                for j in b["ids"]:
                    a,s,step,position,*rest=next(rows)
                    assert (a,s,step,position)==(k,seed,t,j)
                    pred=dict(zip(ARMS,rest[:len(ARMS)],strict=True))
                    gate=rest[len(ARMS)]
                    solo=rest[len(ARMS)+2]
                    hist[pred["frozen"]]+=1
                    label=y[j]
                    def valid(idx):
                        return (before[idx],after[idx])==(before[label],after[label])
                    ok={a:int(valid(pred[a])) for a in ("frozen","global","shared","anchor","scope")}
                    values=dict(n=1,activated=int(gate>=0),solo=int(solo>=0),**ok,
                                fixed=int(ok["scope"]>ok["frozen"]),hurt=int(ok["scope"]<ok["frozen"]))
                    event=["all",f"visit{1+t//7}"]
                    if t>=7:
                        event.append("minority" if groups[label]!=main[t] else "majority")
                        if gate>=0:
                            h=frozen[gate]
                            active=h[pred["global"]]*77>sum(h.values())
                            key="supported" if active else "outside"
                            event.extend((key,event[-1]+"_"+key))
                        else:
                            event.append("off")
                    for z in event:
                        totals[z].update(values)
                frozen[log["room"]].update(hist)
        assert totals["all"]["scope"]==study["worlds"][w]["summary"]["joint"]["correct"]["scope"]
        out[w]=totals
    assert next(rows,None) is None
    return out


if __name__=="__main__":
    for w,d in inspect().items():
        print(w,"subset",*d["all"])
        for key,counts in d.items():
            print(w,key,*counts.values())
