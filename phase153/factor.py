"""Negative control. Re-factor only, with exactly zero additive expert matrix."""
import sys
from pathlib import Path
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'trial153'))
from shared import HERE,ROOT,m,prior,setup,done,write_group
from timing import measure,squared_delta,pack


def sham(cache,plans,c,j,idx):
    seq=[plans[t] for t in cache.order[j]]
    taught,n=prior.lesson(cache,seq[4][0],c,j,0)
    if not n:
        return
    cache.choose(seq[0][0][0])
    base=m.initial()
    for t in range(4):
        base=cache.train(base,seq[t][0])
    st=cache.train(base,seq[4][0])
    q=prior.Pending(cache,st,cache.train(base,taught),4)
    for t in (5,6):
        q.advance(t,seq[t])
    probes=[a[1] for a in seq[:7]]
    keep,_=q.screen(probes)
    u,s,v,e=q.dirs
    assert (s[:,:2]>1.e-10).all()
    # Leave both singular values nonzero to invoke the exact factorization and rotation.
    dirs=(np.zeros_like(u),s,v,e)
    trial=m.shadows(st,dirs)
    folded=m.cat([m.at(trial,0)]+[m.at(trial,1+2*k) for k in range(8)]+[m.merge(st,dirs,keep)])
    init=squared_delta(folded)**.5
    assert init.max()<1.e-5
    for t in (5,6):
        folded=cache.train(folded,seq[t][0])
    pred,impact,probe=measure(cache,folded,idx,probes)
    return dict(j=j,keep=keep,init=init,impact=impact,probe=probe,pred=pred,width=len(idx))


def main():
    start=time.time()
    cache,_,groups=setup()
    for c,plans in enumerate(groups):
        idx=np.r_[np.flatnonzero(cache.rr[:,0]==-1),np.concatenate([x[2] for x in plans])]
        data=[r for j in range(len(cache.order)) if (r:=sham(cache,plans,c,j,idx)) is not None]
        assert len(data)==(31,27)[c]
        write_group(c,**{k:np.stack([x[k] for x in data]) for k in data[0]})
        print('progress',c,len(data),round(time.time()-start,2),flush=True)
    done(start,train_gt=False)


if __name__=='__main__':
    main()
