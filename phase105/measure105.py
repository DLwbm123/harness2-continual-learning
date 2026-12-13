from plan105 import *
from material105 import pool
from material101 import targets,by_domain
from measure101 import contrast,deliver
import json
import numpy as np


def analyze(path):
    y=targets()
    groups=by_domain(y[N:])
    truth=np.asarray(y[N:])
    scores=np.full((len(SEEDS),G,len(LEVELS),4,len(ARMS)),np.nan)
    log=iter(json.loads(row) for row in (path/"decisions.jsonl").read_text().splitlines())
    for i,seed in enumerate(SEEDS):
        library=pool(y,seed)
        pred=np.load(path/f"series{i}.npz",allow_pickle=False)["pred"]
        assert pred.shape==(G,len(LEVELS),4,len(ARMS),D) and pred.dtype==np.uint8 and pred.max()<K
        for t,d in enumerate(mix(seed)):
            for j,h in enumerate(LEVELS):
                s,pos,k,picks,theta=next(log)
                assert (s,pos,k)==(seed,t,h)
                assert np.isfinite(theta).all()
                slices=itinerary(library,t,h)
                for p,b in zip(picks,[b for q in slices for b in q],strict=True):
                    assert {b["ids"][u] for u in p}==set(b["priority"][:len(b["ids"])//5])
                assert np.array_equal(pred[t,0,:,-2],pred[t,j,:,-2])
            ids=groups[d]
            scores[i,d]=(pred[t][...,ids]==truth[ids]).mean(-1)
    assert next(log,None) is None and np.isfinite(scores).all()
    report={}
    for j,name in enumerate(ARMS):
        r=scores[...,j]
        m=r[...,1:].mean(-1)
        net=m-r[...,0]
        metrics={"M":m,"L":net,**{str(k):r[...,i] for i,k in enumerate(CUTS)}}
        items={a:dict(means=x.mean((0,1)).tolist(),nine_one=contrast(x[:,:,2]-x[:,:,0]),
                      three_one=contrast(x[:,:,1]-x[:,:,0]),nine_three=contrast(x[:,:,2]-x[:,:,1]))
               for a,x in metrics.items()}
        pass_speed=all(row["nine_one"]["interval"][1]>0 and row["means"]==sorted(row["means"])
                       for row in (items["M"],items["L"])) and items["128"]["nine_one"]["interval"][1]>=-.01
        report[name]=dict(passed=pass_speed,effects=items)
    target=scores[:,:,2,1:,:].mean(2)
    against={a:contrast(target[:,:,-3]-target[:,:,j]) for a,j in (("fixed",-2),("broken",-1))}
    supported=report["new_learned"]["passed"] and all(q["interval"][1]>0 for q in against.values())
    return dict(arms=report,recipient_nine=against,recipient_pass=supported,identical_control=True)


if __name__=="__main__":
    deliver(HERE,analyze,())
    s=json.loads((HERE/"recorded/summary.json").read_text())
    for arm,q in s["arms"].items():
        r=q["effects"]["L"]
        print(arm,q["passed"],(np.array(r["means"]+r["nine_one"]["interval"])*100).round(3))
