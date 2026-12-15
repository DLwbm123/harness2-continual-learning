"""Estimate surviving evidence-specific signals, then reconstruct the functional update."""
import torch
import numpy as np
from runner import m,tr,est
from residual import Projector,design


def diff(a):
    return (a[::2]-a[1::2])*.5


def paired_effect(cache,frame,idx):
    base,origin,delta,c=frame
    both=m.cat([base,tr.project(origin+delta.sum(0),c)])
    z=cache.score(both,cache.batch(idx)).double()
    return diff(z[1])-diff(z[0])


def fit_rows(X,y,radius):
    kernel=X@X.T
    ridge=kernel.diagonal().mean().clamp_min(1.e-12)
    coef=torch.linalg.solve(kernel+ridge*torch.eye(len(kernel),device=X.device),y)
    v=coef.T@X
    v=v*(radius/v.norm(dim=1,keepdim=True).clamp_min(1.e-14))
    assert torch.isfinite(v).all()
    return v


def evidence(cache,frames,probes,pairs,contexts):
    idx=np.concatenate([i[cache.rr[i,2]<20] for i,_ in probes[:6]])
    final=frames[-1]
    pr=Projector(cache,final,idx)
    radius=final[2].sum(0).norm()
    features=[]
    targets=[]
    sizes=[]
    gains=[]
    no_prefix=[]
    for t,((ix,_),ctx) in enumerate(zip(pairs,contexts)):
        q=np.concatenate([ix,ctx])
        X,z=design(cache,final,q)
        X=diff(X)
        X=X-(X@pr.Q)@pr.Q.T
        margin=diff(z)
        temp=margin.abs().median().clamp_min(1.)
        importance=(-margin/temp).sigmoid()
        effects=torch.stack([paired_effect(cache,f,q) for f in (frames[t],frames[t+1],final)])
        stable=effects.min(0).values.clamp_min(0.)
        current=effects[-1].clamp_min(0.)
        order=np.random.default_rng(177000+t).permutation(len(current))
        labels=importance[:,None]*torch.stack([stable,current,torch.ones_like(stable),stable[order]],1)
        norm=len(X)**.5
        features.append(X/norm)
        targets.append(labels/norm)
        gains.append(torch.stack([stable.mean(),current.mean(),(stable>0).double().mean(),temp]))
        no_prefix.extend([True]*(len(X)//2)+[False]*(len(X)//2))
        sizes.append(len(X))
    x,y=torch.cat(features),torch.cat(targets)
    mask=torch.as_tensor(no_prefix,device='cuda')
    response=fit_rows(x,y,radius)
    simple=fit_rows(x[mask],y[mask,:1],radius)
    candidates=torch.cat([response,simple])
    assert (candidates@pr.Q).abs().max()<1.e-8
    return candidates, radius, torch.stack(gains)


@torch.no_grad()
def propose(cache,frames,probes,pairs,contexts):
    candidates,radius,gain=evidence(cache,frames,probes,pairs,contexts)
    p,origin,delta,c=frames[-1]
    pack=[tr.project(origin+v.reshape(8,768),c) for v in candidates]
    held=[b for _,b in pairs]
    val=est.validate(cache,m.cat([p,*pack]),probes,held)
    affine=est.calibrate(cache,p,pack[0],probes)
    return pack,dict(gains=gain.cpu().numpy(),radius=radius.cpu().numpy(),
                     length=candidates.norm(dim=1).cpu().numpy(),affine=affine,hold=val)
