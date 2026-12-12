"""A receipt can be revisited by later tables without overwriting the evidence."""
from pathlib import Path
from torch import nn
import torch
import torch.nn.functional as F
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase58").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(58)))
from memory import Archive,Apply,Job,Change,Offset,support,ALPHABET,check,prompt,initial_scores
from stats import Moments

PARAM=("uniform","hard","immediate","delayed")
ARMS=("frozen","vote",*PARAM,"joint")


def decide(mask,steps,idx,v,allowed=None):
    ballots=mask[idx]
    totals=ballots.sum(1)
    if allowed is not None:
        totals=totals.masked_fill(~allowed,-1)
    lead=totals.topk(2,dim=1).values
    win=v.masked_fill(totals!=lead[:,:1],-torch.inf).argmax(1)
    ok=ballots.gather(2,win[:,None,None].expand(-1,idx.shape[1],1)).squeeze(2)
    dates=steps[idx]
    diverse=dates.masked_fill(~ok,-1).amax(1)>dates.masked_fill(~ok,99).amin(1)
    reliable=(lead[:,0]-lead[:,1]>=2)&diverse
    return win,reliable


class Bank(Archive):
    def add(self,x,mask,v):
        version=0 if self.x is None else int(self.dates[-1])+1
        hard=super().add(x,mask,v)
        d=torch.full_like(hard,version)
        empty=torch.full_like(hard,-1)
        for n,a in (("dates",d),("v",v),("target",empty.clone()),("written",empty.clone())):
            setattr(self,n,a if version==0 else torch.cat([getattr(self,n),a]))
        return hard

    def infer(self,x,v):
        return decide(self.mask,self.dates,self.neighbors(x),v)

    def revisit(self,ids):
        assert self.dates[-1]>0
        sim=self.x[ids]@self.x.T
        sim.masked_fill_(self.dates[None]==self.dates[ids,None],-torch.inf)
        values,idx=sim.topk(8,dim=1)
        assert values.isfinite().all()
        return decide(self.mask,self.dates,idx,self.v[ids],self.mask[ids])

    def wait(self,t):
        pending=(self.written<0).nonzero().flatten()
        if t>=2:
            for sub in pending.split(512):
                if not len(sub):
                    continue
                y,yes=self.revisit(sub)
                self.target[sub[yes]]=y[yes]
                self.written[sub[yes]]=t
        return (self.written==t).nonzero().flatten()

    def footprint(self):
        return self.size()+sum(t.numel()*t.element_size() for t in (self.v,self.dates,self.target,self.written))


def residual(v,choice):
    if choice.ndim==1:
        choice=F.one_hot(choice,num_classes=v.shape[1]).bool()
    n=choice.sum(1,keepdim=True)
    p=torch.where(choice,.9/n,.1/(v.size(1)-n))
    delta=p.log()-v
    return delta-delta.mean(1,keepdim=True)


class Hybrid(Offset):
    def __init__(self,bank,w,job):
        nn.Module.__init__(self)
        self.bank,self.w=bank,w
        self.u,self.b=job.u,job.b
        self.used=[]

    def forward(self,ids,z,h):
        x=F.normalize(h)
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        v=h@self.u.T/rms
        y,ok=self.bank.infer(x,v)
        self.used.extend(ok.tolist())
        delta=torch.where(ok[:,None],F.one_hot(y,77).float()*5.-v,x@self.w)
        return (delta@self.b)*rms
