"""Exact per-proposal effects on queue residuals. Build cross-terms only for the joint control."""
import sys
from setup80 import stage
import torch
import torch.nn.functional as F
sys.path.insert(0,str(stage(74)))
from counterfactual import normal,one_dimensional,reduce_by_version,target


def individual(x,z,old,new,history,routes,receipts,qty,groups,mode):
    assert mode in ("single","scalar")
    use=torch.where(old!=new)[0]
    m=len(use)
    x,z=x.double(),z.double()
    if not m:
        return use,x.new_empty(0)
    assert len(z)>0
    factor=normal(x)
    prior=z@torch.cholesky_solve(x.T@F.one_hot(old,qty).double(),factor)
    h=z@torch.cholesky_solve(x[use].T,factor)
    c=x.new_zeros(m)
    d=x.new_zeros(m)
    den=x.new_zeros(())
    for k,p in enumerate(routes):
        inside=history==k
        if not inside.any():
            continue
        convert=F.one_hot(p,groups).double()
        err=prior[inside]@convert-F.one_hot(receipts[inside],groups).double()
        i,j=p[old[use]],p[new[use]]
        block=h[inside]
        c+=(block*(err[:,j]-err[:,i])).sum(0)
        if mode=="single":
            d+=block.square().sum(0)*(i!=j)*2.
        else:
            den+=(block@(convert[new[use]]-convert[old[use]])).square().sum()
    if mode=="scalar":
        return use,one_dimensional(c.sum(),den).expand_as(c)
    return use,one_dimensional(c,d)


def coupled(x,z,a,b,hist,tables,received,k,ng):
    # Account for the joint solver only. The original program also timed ablations and a verification refit.
    use=torch.where(a!=b)[0]
    x,z=x.double(),z.double()
    if not len(use):
        return use,x.new_empty(0)
    f=normal(x)
    prior=z@torch.cholesky_solve(x.T@F.one_hot(a,k).double(),f)
    h=z@torch.cholesky_solve(x[use].T,f)
    g,c,_=reduce_by_version(received,prior,h,a,b,use,hist,tables,ng)
    spectral=torch.linalg.eigvalsh(g)[-1].item()
    alpha=torch.zeros_like(c)
    if spectral>1.e-25:
        for _ in range(80):
            alpha=(alpha-(g@alpha+c)/spectral).clamp(0.,1.)
    return use,alpha


def allocate(x,z,a,b,hist,tables,received,k,ng,mode):
    if mode=="joint":
        index,alpha=coupled(x,z,a,b,hist,tables,received,k,ng)
    else:
        index,alpha=individual(x,z,a,b,hist,tables,received,k,ng,mode)
    assert ((0<=alpha)&(alpha<=1)).all()
    counts=dict(proposed=len(index),high=int((alpha>=.5).sum()),mass=float(alpha.sum()))
    return target(a,b,index,alpha,k),counts
