"""Learn only a score for each distinct history of observed queue assignments."""
from pathlib import Path
import sys
import math
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase60").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(60)))
from revision import (Job,Bank,Offset,Apply,Direct,State,ALPHABET,prompt,check,
                      cached_block,support,reconstruct)
from policy import fit

ARMS=("frozen","vote","full","accepted","inner","preserve")


def partition(tables,device):
    order={}
    ids=[order.setdefault(k,len(order)) for k in zip(*tables,strict=True)]
    return torch.tensor(ids,device=device)


def groups(x,y,g):
    """One-hot columns aggregated according to the current refinement."""
    k=len(g)
    values=F.one_hot(y,k).float()
    rows=F.one_hot(g).float()
    fine=fit(x,values)
    combined=fine@rows
    coarse=fit(x,values@rows)
    err=float((combined-coarse).abs().max())
    assert err<1.e-5,err
    scale=math.log(9*(k-1))
    def center(w):
        return scale*(w-w.mean(1,keepdim=True))
    return center(fine),center(coarse),err


def lifted(outer,inside,g,fallback=None):
    """Max within each group is precisely its outer score. No group-size bonus."""
    owner=g[None].expand(len(inside),-1)
    peaks=torch.full_like(outer,-torch.inf)
    peaks.scatter_reduce_(1,owner,inside,reduce="amax",include_self=True)
    delta=inside-peaks.gather(1,owner)
    if fallback is not None:
        # Break exact ties at the maximum using the frozen model.
        base=fallback.masked_fill(delta!=0,-torch.inf)
        top=torch.full_like(outer,-torch.inf)
        top.scatter_reduce_(1,owner,base,reduce="amax",include_self=True)
        delta=delta.masked_fill((delta==0)&(base<top.gather(1,owner)),-.25)
    return outer.gather(1,owner)+delta


class GroupReadout(Offset):
    def __init__(self,job,owner,w,inner=None):
        nn.Module.__init__(self)
        self.u,self.b=job.u,job.b
        self.owner,self.w,self.inner=owner,w,inner
        self.pred=[]

    def forward(self,ids,z,h):
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        x=F.normalize(h)
        v=h@self.u.T/rms
        if self.inner is None:
            score=lifted(x@self.w,v,self.owner)
        else:
            score=lifted(x@self.w,x@self.inner,self.owner,v)
        self.pred.extend(score.argmax(1).tolist())
        return (score*rms-h@self.u.T)@self.b


class Stream:
    def __init__(self,n,k,device):
        self.bank=Bank()
        self.accepted=State(n,k,device)
        self.tables=[]

    def before(self,x,v,frozen):
        p={a:frozen for a in ARMS}
        if self.tables:
            p["vote"]=self.bank.infer(x,v)[0].tolist()
            fine=x@self.fine
            p["full"]=fine.argmax(1).tolist()
            if self.accepted.active:
                p["accepted"]=(x@self.accepted.w).argmax(1).tolist()
            coarse=x@self.coarse
            p["inner"]=lifted(coarse,fine,self.g,v).argmax(1).tolist()
            p["preserve"]=lifted(coarse,v,self.g).argmax(1).tolist()
        return p

    def after(self,x,v,receipts,table):
        t=len(self.tables)
        self.tables.append(table)
        self.bank.add(x,support(receipts,table,x.device),v)
        winners,ok=reconstruct(self.bank,t)
        state=self.accepted.apply(self.bank,winners.masked_fill(~ok,-1),"revise")
        self.g=partition(self.tables,x.device)
        self.fine,self.coarse,err=groups(self.bank.x,winners,self.g)
        return dict(columns=self.coarse.shape[1],coefficients=self.coarse.numel(),
                    accepted=state["active"],error=err,archive=self.bank.footprint())

    def offset(self,a,job):
        if a=="frozen":
            return None
        if a=="vote":
            return Apply(self.bank,"vote",job)
        if a=="accepted":
            return Direct(job,self.accepted.w) if self.accepted.active else None
        if a=="full":
            return Direct(job,self.fine)
        assert a in ("inner","preserve")
        return GroupReadout(job,self.g,self.coarse,self.fine if a=="inner" else None)
