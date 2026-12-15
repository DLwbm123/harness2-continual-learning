"""Determine whether re-grouping the same parameters explains replay discrepancies."""
import time
from pathlib import Path
import numpy as np
import torch
from runner import m,setup,inputs,sequence,Censored,tr,est,ROOT,done


def main():
    start=time.time()
    cache,groups,all_plans=setup()
    inputs(cache,all_plans,169,False)
    c,j=0,5
    plans=all_plans[c]
    targets=[Censored(q[0]) for q in groups[c]]
    checks=[Censored(q[2]) for q in groups[c]]
    _,counts,paths,frames,_=sequence(cache,c,j,plans,targets,True)
    probes=[(plans[t][1][0],checks[t]) for t in cache.order[j]]
    legacy,_=tr.decide(cache,paths,probes)
    old=np.concatenate([q[2] for q in plans])
    with np.load(ROOT/'trial167'/'out0.npz') as f:
        six=f['final'][0,j,2]
    with np.load(ROOT/'trial170'/'out0.npz') as f:
        eight=f['final'][0,j,1]
    ids=np.flatnonzero(six!=eight)
    assert len(ids)==1 and ids[0]==906
    data=[]
    for b in (1,6,8):
        state=m.cat([legacy[0]]*b)
        y=cache.predict(state,old)
        assert (y==y[:1]).all()
        z=est.score(cache,state,old[512:1024])[0,906-512].item()
        data.append(dict(batch=b,to_six=int((y[0]!=six).sum()),to_eight=int((y[0]!=eight).sum()),margin=z))
    print(data)
    assert data[1]['to_six']==data[2]['to_eight']==0
    done(start,train_gt=False,observations=data)


if __name__=='__main__':
    main()
