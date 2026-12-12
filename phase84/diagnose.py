"""Separate the effects of reading the dominant room, falling back and switching rooms."""
from material import labels,make
from plan84 import HERE,SCENES,SEEDS,ARMS
import json
from collections import Counter,defaultdict


def report():
    truth=labels()
    items=map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines())
    out={}
    for k,scene in enumerate(SCENES):
        d=defaultdict(Counter)
        for s in SEEDS:
            flows,groups,cohort,tables=make(truth,s,scene)
            for t,z in enumerate(flows):
                p,q=tables[t:t+2]
                for j in z["ids"]:
                    w,seed,step,idx,*entries=next(items)
                    assert (w,seed,step,idx)==(k,s,t,j)
                    if t<7:
                        continue
                    score=dict(zip(ARMS,entries[:len(ARMS)],strict=True))
                    _,dominant,route=entries[len(ARMS):len(ARMS)+3]
                    kind="frozen" if route<0 else ("shared" if not route else
                         ("dominant" if route==dominant else "other"))
                    y=truth[j]
                    def success(a):
                        v=score[a]
                        return int((p[y],q[y])==(p[v],q[v]))
                    field="primary" if cohort[y]==groups[t] else "secondary"
                    for key in (kind,field+"_"+kind):
                        d[key].update(n=1,**{a:success(a) for a in ("shared","old_local","dominant","mixture")})
        out[scene]=d
    assert next(items,None) is None
    return out


if __name__=="__main__":
    for k,rows in report().items():
        for key,v in rows.items():
            print(k,key,*v.values())
