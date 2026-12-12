"""Changes in a temporary short readout evaluated on entirely different rows."""
import torch
import torch.nn.functional as F
import random


def normal(x):
    g=x.T@x
    g.diagonal().add_(.01)
    return torch.linalg.cholesky(g)


def target(a,b,index,w,k):
    p=F.one_hot(a,k).double()
    p[index]=p[index]*(1.-w[:,None])+F.one_hot(b[index],k)*w[:,None]
    return p


def one_dimensional(c,d):
    return torch.where(d>1.e-25,(-c/d.clamp_min(1.e-25)).clamp(0.,1.),0.)


def reduce_by_version(votes,prior,operators,old,new,change,held,table,keys):
    # H has only the columns that can move. Collapse the wide directional tensor
    # into a small Gram matrix via the inner product of two Kronecker products.
    g=prior.new_zeros(len(change),len(change))
    c=prior.new_zeros(len(change))
    base=prior.new_zeros(())
    for t,p in enumerate(table):
        where=held==t
        if not where.any():
            continue
        transfer=F.one_hot(p,keys).double()
        residual=prior[where]@transfer-F.one_hot(votes[where],keys).double()
        direction=transfer[new[change]]-transfer[old[change]]
        z=operators[where]
        g+=(z.T@z)*(direction@direction.T)
        c+=((z.T@residual)*direction).sum(1)
        base+=residual.square().sum()
    return g,c,base


def program(queries,witnesses,a,b,versions,tables,receipts,k,keys,seed):
    assert len(a)==len(b)==len(queries)
    assert len(witnesses)==len(versions)==len(receipts)
    take=torch.where(a!=b)[0]
    x,z=queries.double(),witnesses.double()
    m=len(take)
    if m==0 or not len(z):
        empty=x.new_zeros(m)
        assert not m
        return take,dict(joint=empty,scalar=empty,separate=empty,shuffle=empty,all_off=empty,all_on=empty),{}
    factor=normal(x)
    prior=z@torch.cholesky_solve(x.T@F.one_hot(a,k).double(),factor)
    h=z@torch.cholesky_solve(x[take].T,factor)
    g,c,base=reduce_by_version(receipts,prior,h,a,b,take,versions,tables,keys)
    spectral=torch.linalg.eigvalsh(g)[-1].item()
    weight=torch.zeros_like(c)
    if spectral>1.e-25:
        for _ in range(80):
            weight=(weight-(g@weight+c)/spectral).clamp(0.,1.)
    s=one_dimensional(c.sum(),g.sum())
    order=list(range(m))
    random.Random(seed).shuffle(order)
    arms=dict(joint=weight,scalar=s.expand_as(weight),separate=one_dimensional(c,g.diagonal()),
              all_on=torch.ones_like(weight),all_off=torch.zeros_like(weight),shuffle=weight[order])
    costs={a_:float(base+2*c@v+v@g@v) for a_,v in arms.items()}
    assert costs["joint"]<=costs["all_off"]+1.e-7
    assert (g.diagonal()>=-1.e-10).all() and torch.isfinite(weight).all()
    # Refit the entire temporary readout once and verify the real queue-space cost.
    updated=target(a,b,take,weight,k)
    actual=z@torch.cholesky_solve(x.T@updated,factor)
    reduced=z.new_zeros(len(z),keys)
    reduced.scatter_add_(1,tables[versions],actual)
    check=(reduced-F.one_hot(receipts,keys)).square().sum().item()
    error=abs(costs["joint"]-check)
    assert error<max(1.e-7,1.e-9*check)
    return take,arms,dict(costs=costs,check=error,coefficient=float(s),largest=spectral,
                          invisible=int((g.diagonal()<=1.e-25).sum()),witnesses=len(z))
