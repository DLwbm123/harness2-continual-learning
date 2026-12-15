"""At the end of task six, edit the existing rank-four factors and continue ordinary training."""
import numpy as np
import torch
from runner import est,tr,m,prior,fit_trace,update
from redirect import evidence


def ordinary(cache,state,plan,target,original,teacher=None):
    if original:
        return fit_trace(cache,state,plan if teacher is None else teacher,.0005)[0][-1]
    return update.fit(cache,state,plan,target,teacher)


@torch.no_grad()
def write(state,v,c):
    a,b=state
    d=torch.einsum('h,ehr->er',c,b[0].double())
    dv=d/d.square().sum(1,keepdim=True).clamp_min(1.e-20)
    new=(a[0].double()+dv[:,:,None]*v[:,None,:])[None].float(),b
    error=(tr.row(new,c)-tr.row(state,c)-v).abs().max()
    relative=(new[0]-a).double().norm()/a.double().norm()
    assert torch.isfinite(error) and error<1.e-5
    return new, torch.stack([error,relative,v.norm()])


def start(cache,c,j,plans,targets,original):
    order=cache.order[j]
    post=[None]*8
    active=cache.choose(plans[order[0]][0][0])
    paths={0:m.initial()}
    states=[]
    for k,t in enumerate(order[:6]):
        plan,_,test=plans[t]
        def step(state,extra=None):
            return ordinary(cache,state,plan,targets[t],original,extra)
        if k==4:
            teacher,count=prior.lesson(cache,plan,c,j,0)
        new={a:step(b) for a,b in paths.items()}
        if k==4 and count:
            new[1]=step(paths[0],teacher)
        paths=new
        if k>=4:
            states.append(est.snapshot(paths,cache))
        if k<5:
            post[t]=cache.predict(paths[0],test)[0]
    return active,count,paths,states,post


@torch.no_grad()
def propose(cache,states,probes,pair,ctx):
    final=states[-1]
    _,v,d,c=final
    retained=est.retention(cache,final,probes[:5])
    moments=[est.intervention(cache,state,pair[0]) for state in states]
    temporal,terminal=[est.optimize(est.average(vals),retained)[0] for vals in (moments,moments[-1:])]
    delta=[(torch.as_tensor(b,device='cuda')[:,:,None]*d).sum(0) for b in (temporal,terminal)]
    r,radius,diag=evidence(cache,states,probes[:5],[pair],[ctx])
    assert torch.allclose(radius,d[0].norm()) and not d[1].any()
    changes=[d[0],*delta,*[u.reshape_as(v) for u in r[[0,2,3]]]]
    summary=dict(beta=np.stack([temporal,terminal]),radius=radius.cpu().numpy(),
                 stability=diag[0].cpu().numpy())
    return changes,summary
