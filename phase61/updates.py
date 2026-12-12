"""Changes of interpretation share the initial solver. Keep an explicit reversible right-hand side."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase60").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(60)))
from revision import (code,cached_block,Apply,Change,Job,ALPHABET,prompt,check,support,Bank,
                      Moments,residual)
from slow import decide

PATCH=("all","margin","gap","separate")
PARAM=("immediate",*PATCH)
ARMS=("frozen","vote",*PARAM)


def initial(bank,t,current):
    if not t:
        return bank.winner
    return bank.revisit(current)[0]


def distinguish(bank,ids,prior):
    sims=bank.x[ids]@bank.x.T
    sims.masked_fill_(bank.dates[ids,None]==bank.dates[None],-torch.inf)
    strength,idx=sims.topk(8,dim=1)
    assert strength.isfinite().all()
    b,reliable=decide(bank.mask,bank.dates,idx,bank.v[ids],bank.mask[ids])
    def contains(y):
        return bank.mask[idx,y[:,None]]
    a=prior[ids]
    pos=contains(b)&~contains(a)
    neg=contains(a)&~contains(b)
    gap=(pos.sum(1)-neg.sum(1))>=2
    dates=bank.dates[idx]
    diverse=dates.masked_fill(~pos,-1).amax(1)>dates.masked_fill(~pos,99).amin(1)
    return torch.stack([b,torch.where(reliable,b,a),torch.where(gap,b,a),torch.where(gap&diverse,b,a)],1)


def propose(bank,prior,t):
    if t==0:
        return {a:prior for a in PATCH}
    ids=(bank.dates<t).nonzero().flatten()
    old=torch.cat([distinguish(bank,g,prior) for g in ids.split(512)])
    y=torch.cat([old,prior[len(ids):,None].expand(-1,len(PATCH))])
    assert bank.mask.gather(1,y).all()
    return dict(zip(PATCH,y.unbind(1),strict=True))


class Patches(Moments):
    def __init__(self,n,k,device):
        super().__init__(n,k,device)
        self.prior=torch.empty(0,dtype=torch.long,device=device)
        self.patch={a:torch.zeros_like(self.target) for a in PATCH}
        self.installed={a:self.prior for a in PATCH}
        self.params={}

    def advance(self,bank,t,x,v):
        current=torch.arange(len(self.prior),len(bank.x),device=x.device)
        now=initial(bank,t,current)
        self.prior=torch.cat([self.prior,now])
        self.add(x,residual(v,now))
        actions=propose(bank,self.prior,t)
        info={}
        for a,y in actions.items():
            before=torch.cat([self.installed[a],now])
            changed=before!=y
            if changed.any():
                dx=bank.x[changed].double()
                dy=(code(y[changed])-code(before[changed])).double()
                self.patch[a].addmm_(dx.T,dy)
            info[a]=dict(updated=int(changed.sum()),active=int((y!=self.prior).sum()),
                         restored=int(((y==self.prior)&changed).sum()))
            self.installed[a]=y
        g=self.gram.clone()
        g.diagonal().add_(.01)
        l=torch.linalg.cholesky(g)
        self.params={"immediate":torch.cholesky_solve(self.target,l).float()}
        for a,p in self.patch.items():
            self.params[a]=torch.cholesky_solve(self.target+p,l).float()
        assert all(torch.isfinite(w).all() for w in self.params.values())
        return info

    def check(self,bank):
        fresh=Moments(*self.w.shape,self.w.device)
        fresh.add(bank.x,residual(bank.v,self.installed["separate"]))
        error=float((fresh.fit()-self.params["separate"]).abs().max())
        assert error<5.e-4,error
        return error

    def footprint(self):
        return self.size()+self.target.numel()*self.target.element_size()+self.prior.numel()*16
