"""Local post-seal evaluation. Never stage this file or its sources on the GPU worker."""
from pathlib import Path
import sys
import numpy as np
from audit_blind import HERE,OUT,PRIOR,RUN,PUB,read,positions,job,output
sys.path.insert(0,str(HERE.parent/'phase150'))
from score import answers,segments,hits,OLD
sys.path.insert(0,str(HERE.parent/'phase125'))
from schedule import orders

OLD=np.array(OLD)


def truths():
    old,_=answers(RUN/'phase131','groups',tuple(OLD),2,24)
    return old


def oldpos(c):
    rr=positions()
    return rr[(rr[:,0]==c)&(rr[:,2]>=24)]


def transferpos():
    rr=positions()
    return rr[rr[:,0]==-1]


def evalflags(raw,pos,truth,offset=0):
    result=hits(raw,pos,truth,offset)
    assert raw.dtype==bool
    return result


def diagnostics(margin,task):
    """Return per-operation deployment and probability diagnostics without publishing labels."""
    start=0
    records=[]
    for y in task:
        end=start+y.size
        z=margin[...,start:end].astype(float).reshape(margin.shape[:-1]+y.shape)
        p=1/(1+np.exp(-z.clip(-60,60)))
        pred=np.maximum.accumulate(z>0,axis=-2)
        cdf=1-np.cumprod(1-p,axis=-2)
        diff=(pred!=y)
        first=np.argmax(diff.any(-1),axis=-1)
        right=~diff.any(axis=(-2,-1))
        ones=np.ones_like(z)
        vals=[pred&~y,~pred&y,ones*(~y),ones*y,pred,z>0,z,(cdf-y)**2,
              cdf>.5,(cdf>.5)!=pred]
        flat=[v.sum(axis=(-2,-1)) for v in vals]
        flat.extend([right,((cdf>.5)==y).all(axis=(-2,-1)),~right&(first==0),
                     ~right&(first>0),np.ones_like(first)])
        records.append(np.stack(flat,axis=-1))
        start=end
    assert start==margin.shape[-1]
    return np.sum(records,axis=0)
