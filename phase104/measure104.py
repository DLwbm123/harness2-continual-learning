from plan104 import *
from measure101 import deliver,matrices,trends,contrast
from material101 import targets,stream,by_domain
import json
import numpy as np


def analyze(path):
    y=targets()
    truth=np.array(y[N:])
    pos=by_domain(y[N:])
    meta=np.full((len(SEEDS),G,G,len(RESET),4),np.nan)
    records=iter(map(json.loads,(path/"decisions.jsonl").read_text().splitlines()))
    def series():
        for rep,seed in enumerate(SEEDS):
            x=np.load(path/f"series{rep}.npz",allow_pickle=False)["pred"]
            assert x.shape==(G,31,len(ARMS)+len(RESET),D)
            group=stream(seed,y)
            for roll in range(G):
                for h,d in enumerate(rotate(mix(seed),roll)):
                    s,r,step,picks,t=next(records)
                    assert (s,r,step)==(seed,roll,h)
                    assert np.isfinite(t).all() and (h>0 or np.count_nonzero(t)==0)
                    for b,pick in zip(rotate(group,roll)[h],picks,strict=True):
                        selected={b["ids"][i] for i in pick}
                        assert selected==set(b["priority"][:len(b["ids"])//5])
                    ids=pos[d]
                    pred=x[roll,3*h+1:3*h+4,len(ARMS):][:,:,ids]
                    cold=x[roll,0,0,ids]
                    m=meta[rep,h,d]
                    m[:,1:]=(pred==truth[ids]).mean(-1).T
                    m[:,0]=(cold==truth[ids]).mean()
                    if h==0:
                        assert np.array_equal(pred,x[roll,1:4,:3][:,:,ids])
                        assert (pred==pred[:,:1]).all()
            yield x[:,:,:len(ARMS)]
    out=matrices(series(),[mix(s) for s in SEEDS],None,y,ARMS)
    assert next(records,None) is None and np.isfinite(meta).all()
    out["recipient"]={a:trends(meta[:,:,:,i]) for i,a in enumerate(RESET)}
    delta=meta[:,:,:,0,1:].mean(-1)
    out["recipient_comparison"]={}
    for j,b in enumerate(RESET[1:],1):
        change=delta-meta[:,:,:,j,1:].mean(-1)
        out["recipient_comparison"][b]=dict(all_history=contrast(change[:,1:].mean(1)),
                long=contrast(change[:,7:].mean(1)),per_length=[contrast(change[:,h]) for h in range(G)])
    out["recipient_pass"]=out["recipient"]["learned"]["passed_speed"] and all(
        a["all_history"]["interval"][1]>0 for a in out["recipient_comparison"].values())
    out["passed"]=out["recipient_pass"] and all(
            out["arms"]["learned"][k] for k in ("passed_speed","passed_retention"))
    return out


if __name__=="__main__":
    deliver(HERE,analyze,ARMS[:1])
