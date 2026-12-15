"""Two-factor interpolation with an analytically bounded decision-row correction."""
import torch
import numpy as np
from runner import tr,est
from imprint import write
from continuation import main

ARMS=list('OPFDBIMJXANC')


def mix(p,f,c,t,correct=True):
    """One scalar per expert, shared training coordinates, in double before final casting."""
    a,b=(q[0].double() for q in p)
    af,bf=(q[0].double() for q in f)
    t=t.reshape(-1,1,1).double()
    assert t.min()>=0 and t.max()<=1
    m=a*(1-t)+af*t
    n=b*(1-t)+bf*t
    d=torch.einsum('h,ehr->er',c,n)
    weight=t[:,:,0]*(1.-t[:,:,0])*torch.einsum('h,ehr->er',c,bf-b)
    r=torch.einsum('er,eri->ei',weight,af-a)
    denom=d.square().sum(1)+weight.square().sum(1)
    diff=d[:,:,None]*r[:,None,:]/denom.clamp_min(1.e-35)[:,None,None]
    bound=(af-a).norm(dim=(1,2))
    assert (diff.norm(dim=(1,2))<=.5*bound+1.e-10).all()
    after=(m+diff if correct else m)
    assert ((after-a).norm(dim=(1,2))<=1.5*bound+1.e-10).all()
    y=after[None].float(),n[None].float()
    origin=tr.row(p,c)
    v=t[:,0]*(tr.row(f,c)-origin)
    err=tr.row(y,c)-origin-v
    assert err.norm()<=r.norm()+1.e-6
    endpoint=((t[:,0,0]==0)|(t[:,0,0]==1))
    assert err[endpoint].norm()<1.e-8
    stats=torch.stack([r.norm(),err.norm(),(after-a).norm()/a.norm(),(n-b).norm()/b.norm().clamp_min(1.e-20),
                       (diff.norm(dim=(1,2))/bound.clamp_min(1.e-20)).max()])
    return y,stats


def estimate(cache,states,probes,pair):
    retained=est.retention(cache,states[-1],probes[:5])
    moments=[est.intervention(cache,state,pair[0]) for state in states]
    return np.stack([est.optimize(est.average(v),retained)[0] for v in (moments,moments[-1:])])


@torch.no_grad()
def factor(cache,paths,states,probes,pair,ctx):
    p,f=paths[0],paths[max(paths)]
    _,v,delta,c=states[-1]
    beta=estimate(cache,states,probes,pair)
    t,end=torch.as_tensor(beta[:,0],device=c.device,dtype=torch.float64)
    delta_t=t[:,None]*delta[0]
    direct,d=write(p,delta_t,c)
    raw,d0=mix(p,f,c,t,False)
    perm=np.random.default_rng(183444).permutation(8)
    out=[mix(p,f,c,k) for k in (t,end,t.mean().expand_as(t),t[perm])]
    assert out[0][1][1]<=d0[1]+1.e-6
    rows=np.stack([v[1].cpu().numpy() for v in out])
    models=[p,f,direct,out[0][0],raw,*[y for y,d in out[1:]]]
    return models,[d],dict(beta=beta,changes=rows,raw=d0.cpu().numpy())


if __name__=='__main__':
    main(job=183,arms=ARMS,reference=4,factor=factor,threshold=True)
