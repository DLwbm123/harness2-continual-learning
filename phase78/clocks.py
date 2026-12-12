"""One model, two temporally asymmetric observations. No state labels or system request annotations."""
from spec78 import TRAIN
from intervals import Job,Binary,Moments,initial_scores
import torch
import torch.nn.functional as F


def distribution(given,asked,seen):
    assert seen[:,0].all()
    p=given.double().sigmoid().clamp(.01,.99)*seen
    r=asked.double().sigmoid().clamp(.01,.99)*seen
    r[:,0]=1.
    f=p*F.pad((1.-p).cumprod(1)[:,:-1],(1,0),value=1.)
    f=f/f.sum(1,keepdim=True)
    b=r*F.pad((1.-r).flip(1).cumprod(1).flip(1)[:,1:],(0,1),value=1.)
    both=(f*b).sqrt()
    d=dict(given=f,asked=b,hard=F.one_hot(b.argmax(1),b.shape[1]).double(),
           linear=(b+f)/2,pooled=both/both.sum(1,keepdim=True))
    assert tuple(d)==TRAIN
    for m in d.values():
        assert (m.sum(1)-1.).abs().max()<1e-9 and not m[~seen].any()
    return d


def risk(index,seen,mass):
    active=mass.flip(1).cumsum(1).flip(1)
    ix=index[seen]
    buf=torch.empty(len(ix),2,dtype=torch.float64,device=ix.device)
    buf[ix]=torch.stack((mass[seen],active[seen]),1)
    y,w=buf.unbind(1)
    return (y/w.clamp_min(1e-30))[:,None],w


class Write:
    def __init__(self,job,models):
        self.fit={a:Moments(job.u.shape[1],1,job.u.device) for a in models}

    def update(self,x,index,seen,d):
        assert set(d)==set(self.fit)
        m={}
        for a,v in d.items():
            y,w=risk(index,seen,v)
            learner=self.fit[a]
            learner.add(x,y,w)
            learner.fit(.01)
            m[a]=float(w.sum())
        return m

    def commit(self,x,index,seen,given,asked):
        d=distribution(given[index],asked[index],seen)
        info=self.update(x,index,seen,d)
        return torch.stack([m.argmax(1) for m in d.values()],1).tolist(),info

    def privileged(self,x,index,seen,lower):
        # Separate parameter object and separate call after other learners have committed.
        assert tuple(self.fit)==("early",)
        low=torch.tensor([j for p in lower for j in p],device=x.device)
        assert len(low)==len(index) and (low<seen.sum(1)).all()
        return self.update(x,index,seen,dict(early=F.one_hot(low,index.shape[1]).double()))


def timeline(traces,device):
    # Convert turns-first records into a field x time matrix of indices.
    total=sum(len(row)*len(row[0]) for row in traces)
    seq=[]
    for d in traces:
        assert 0<len(d)<=8 and len(d[0])>0
        for col in zip(*d,strict=True):
            seq.append(list(col)+[-1]*(8-len(col)))
    ix=torch.tensor(seq,device=device)
    valid=ix>=0
    assert torch.equal(ix[valid].sort().values,torch.arange(total,device=device))
    return ix.clamp_min(0),valid
