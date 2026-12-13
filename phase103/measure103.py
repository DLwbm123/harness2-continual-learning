from plan103 import *
from measure101 import deliver,matrices
from material101 import targets
import numpy as np
import json


def analyze(path):
    y=targets()
    prev=stage(101)/"recorded"
    history=iter(json.loads(x) for x in (prev/"decisions.jsonl").read_text().splitlines())
    for x in (path/"decisions.jsonl").read_text().splitlines():
        s,a,t,p,note=json.loads(x)
        q,r,u,obs,_=next(history)
        assert [s,a,t,p]==[q,r,u,obs["pick"]]
    assert next(history,None) is None
    totals=[0,0]
    def series():
        for i in range(len(SEEDS)):
            a=np.load(path/f"series{i}.npz",allow_pickle=False)["pred"]
            b=np.load(prev/f"series{i}.npz",allow_pickle=False)["pred"]
            totals[0]+=int((a[:,:,-2:]==b[:,:,:2]).sum())
            totals[1]+=int(b[:,:,:2].size)
            yield a
    out=matrices(series(),[mix(s) for s in SEEDS],None,y,ARMS)
    a=out["arms"]["both"]
    out["fidelity"]=totals
    out["passed"]=bool(totals[0]/totals[1]>=.9999 and a["passed_speed"] and a["passed_retention"]
                    and all(out["pairs"]["both-"+b]["learn"]["interval"][1]>0 for b in ("discount","shuffle")))
    return out


if __name__=="__main__":
    deliver(HERE,analyze,ARMS[:1])
