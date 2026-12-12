"""Joint reduced-rank ridge with one scale per target block and an unpenalized intercept."""
from plan82 import RANK
import torch


def center(y):
    y=y.double()
    mu=y.mean(0)
    x=y-mu
    return x,mu,x.square().sum(1).mean().sqrt().clamp_min(1.e-10)


def learn(x,blocks,r=RANK):
    n,p=x.shape
    assert all(len(y)==n and y.device==x.device for y in blocks)
    x,mean,_=center(x)
    c=x.T@x
    c.diagonal().add_(.01)
    l=torch.linalg.cholesky(c)
    del c
    scaled=torch.linalg.solve_triangular(l,x.T,upper=False)
    scatter=x.new_zeros(p,p)
    pieces=[]
    for y in blocks:
        target,mu,norm=center(y)
        b=(scaled@target)/norm
        scatter.addmm_(b,b.T)
        pieces.append((b,mu,norm))
    s,u=torch.linalg.eigh(scatter)
    top=u[:,-r:].contiguous()
    share=float(s[-r:].sum()/s.sum().clamp_min(1.e-12))
    encode=torch.linalg.solve_triangular(l.T,top,upper=True)
    decode=torch.cat([(top.T@b)*norm for b,m,norm in pieces],dim=1)
    origin=torch.cat([m for b,m,norm in pieces])
    model=Estimate(mean.float(),encode.float(),origin.float(),decode.float())
    return model,dict(share=share,params=model.size,rank=r)


class Estimate:
    def __init__(self,mean,encode,base,decode):
        self.mean=mean
        self.encode=encode
        self.base=base
        self.decode=decode
        pts=(mean,encode,base,decode)
        assert all(p.isfinite().all() for p in pts)
        self.size=sum(p.numel() for p in pts)

    def __call__(self,x):
        z=(x-self.mean)@self.encode
        return torch.addmm(self.base,z,self.decode)
