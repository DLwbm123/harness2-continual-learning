"""Decompose counterfactual descendants in the actual two-token decision subspace."""
import numpy as np
import torch
from allowed import estimate


def discriminant(cache):
    return cache.norm.double()*(cache.head[0].double()-cache.head[1].double())


def row(state,c):
    a,b=state
    return torch.einsum('h,ehr,eri->ei',c,b[0].double(),a[0].double())


def project(v,c):
    # E x I to two factors with one row per expert.
    a=v[None,:,None,:].contiguous().float()
    b=(c/c.square().sum())[None,None,:,None].expand(1,len(v),-1,-1).contiguous().float()
    return a,b


def contribution(paths,c):
    mask=max(paths)
    v=[row(paths[k&mask],c) for k in range(4)]
    contrast=torch.stack([.5*((v[1]-v[0])+(v[3]-v[2])),
                          .5*((v[2]-v[0])+(v[3]-v[1]))])
    error=float((v[3]-v[0]-contrast.sum(0)).abs().max())
    assert error<1.e-8
    for s in range(2):
        if not (mask&(1<<s)):
            assert not torch.count_nonzero(contrast[s])
    return v[0],v[3],contrast,error


def design(cache,base,contrast,probes):
    pieces=[]
    residual=[]
    curvature=[]
    a,b=base
    for k,(idx,obj) in enumerate(probes):
        x,main,skip=cache.batch(idx)
        z=cache.score(base,(x,main,skip))[0].double()
        mass,risk=obj.posterior(z)
        info=(cache.rr[idx,2]<20)
        assert (cache.rr[idx,2]//8==2).all()
        use=torch.as_tensor(info,device=z.device)
        p=z.sigmoid()
        importance=(.5/(6 if k<6 else 2))/risk[use].sum().clamp_min(1.)
        # Same denominator for all proposed directions at the observed unedited state.
        low=torch.einsum('eni,eri->ner',x,a[0])
        change=torch.einsum('ner,ehr->nh',low,b[0])
        rms=((change+main+skip).double().square().mean(-1)+1.e-6).sqrt()
        G=torch.einsum('eni,sei->nse',x.double(),contrast).flatten(1)/rms[:,None]
        pieces.append(G[use])
        residual.append((importance*(mass-p*risk))[use])
        curvature.append((importance*risk*p*(1-p))[use])
    G=torch.cat(pieces)
    r=torch.cat(residual)
    w=torch.cat(curvature)
    beta,lam,degrees=estimate(G,r,w)
    scalar,lam0,deg0=estimate(G.sum(1,keepdim=True),r,w)
    return beta.view(*contrast.shape[:2]),scalar.item(),[lam,degrees,lam0,deg0]


def acceptance(cache,states,probes):
    # All four alternatives have rank one. A branch never compares to a different rank.
    states=tuple(torch.cat(v) for v in zip(*states))
    scores=[]
    for idx,obj in probes:
        z=cache.score(states,cache.batch(idx),True)
        scores.append(obj.evaluate((z[...,0]-z[...,1]).double()))
    values=torch.stack(scores).cpu().numpy()
    assert np.isfinite(values).all()
    gain=(values[:,1:]-values[:,:1])*np.array([-1.,1.])
    rr=np.stack([gain[:6].mean(0),gain[6:].mean(0)],axis=1)
    b,h=rr[...,0],rr[...,1]
    keep=((h.min(-1)>=-1.e-10)&(h.max(-1)>1.e-10))|(
          (np.abs(h).max(-1)<=1.e-10)&(b.min(-1)>=-1.e-10)&(b.max(-1)>1.e-8))
    return keep,rr


@torch.no_grad()
def decide(cache,paths,probes):
    c=discriminant(cache)
    ordinary,all_taught,contrast,error=contribution(paths,c)
    beta,q,info=design(cache,paths[0],contrast,probes)
    just=project(ordinary,c)
    full=project(all_taught,c)
    one=project(ordinary+q*contrast.sum(0),c)
    spectrum=project(ordinary+(contrast*beta[...,None]).sum(0),c)
    keep,gain=acceptance(cache,[just,full,one,spectrum],probes)
    states=[just,full,full if keep[0] else just,one if keep[1] else just,
            spectrum,spectrum if keep[2] else just]
    if len(paths)==1:
        assert not keep.any() and not beta.any() and q==0.
    return states,dict(beta=beta.cpu().numpy(),scalar=q,info=info,error=error,keep=keep,gain=gain,
                       lengths=contrast.norm(dim=2).cpu().numpy())
