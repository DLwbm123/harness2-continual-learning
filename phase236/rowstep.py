"""Transport the contrast in decoder coordinates and resolve repeated input conflicts."""
import numpy as np
import torch
from torch.nn import functional as F
from runner import tr
from stream import ordinary


class WithRow:
    """Inject only the discriminant component. Differentiate through the ordinary adapter."""
    def __init__(self,cache,ids,v,axis):
        x,main,h=cache.batch(ids)
        self.cache=cache
        self.ids=ids
        self.score=cache.score
        self.flat=x.double().transpose(0,1).flatten(1)
        self.energy=self.flat.square().sum(1)
        self.unedited=(x,main,h)
        self.response=self.flat@v.flatten()
        delta=self.response[:,None]*(axis/axis.square().sum())[None,:]
        self.edited=(x,main+delta.float(),h)

    def batch(self,ids):
        assert np.array_equal(self.ids,ids)
        return self.edited

    def conflict(self,state,plan,objective,original):
        z=self.score(state,self.unedited)[0].detach().requires_grad_(True)
        v=self.score(state,self.edited)[0].detach()-z.detach()
        if original:
            loss=(F.binary_cross_entropy_with_logits(z,plan[1],reduction='none')*plan[2]).sum()
        else:
            loss=objective.nll(z)
        g,=torch.autograd.grad(loss,z)
        effect=g*v
        assert torch.isfinite(effect).all()
        return (effect>0)&(self.energy>0),effect


def remove(v,x):
    if not len(x):
        return v,0,0.
    gram=x@x.T
    vals,basis=torch.linalg.eigh(gram)
    take=vals>vals.max()*1.e-10
    u=basis[:,take]
    start=x@v.flatten()
    weight=u@((u.T@start)/vals[take])
    result=v-(x.T@weight).view_as(v)
    # Small singular directions can be dropped. Verify the retained space, not just the norm.
    residual=x@result.flatten()
    den=(x.norm()*v.norm()).clamp_min(1.e-24)
    error=((u.T@residual).norm()/den).item()
    assert torch.isfinite(result).all() and error<1.e-6
    assert result.norm()<=v.norm()*(1+1.e-7)+1.e-12
    return result,int(take.sum()),error


def advance(cache,state,v,axis,plan,obj,original):
    run=WithRow(cache,plan[0],v,axis)
    before,g=run.conflict(state,plan,obj,original)
    after=ordinary(run,state,plan,obj,original)
    late,h=run.conflict(after,plan,obj,original)
    return run,after,before,late,g,h


def correct(trajectory,v,kind,seed,control=None):
    run,after,early,late,g,h=trajectory
    persist=early&late
    use=persist
    if kind=='I':
        use=early
    if kind=='L':
        use=late
    if kind=='R':
        ids=torch.where(run.energy>0)[0].cpu().numpy()
        rng=np.random.default_rng(seed)
        subset=rng.choice(ids,size=control[0],replace=False)
        use=torch.zeros_like(early)
        use[torch.as_tensor(subset,device=use.device)]=True
    if kind=='S':
        target=control[1]
        assert target<=v.norm()+1.e-7
        selected=v*(target/v.norm().clamp_min(1.e-24))
        rank,err=0,0.
        use=torch.zeros_like(early)
    else:
        selected,rank,err=remove(v,run.flat[use])
    size=v.norm().clamp_min(1.e-24)
    response=run.flat@selected.flatten()
    local=max(1.e-24,float(run.response[use].norm()))
    rate=float(response[use].norm())/local
    metrics=np.array([int((run.energy>0).sum()),int(early.sum()),int(late.sum()),int(persist.sum()),
                      int(use.sum()),rank,float(v.norm()),float(selected.norm()),float((v-selected).norm()/size),
                      err,rate,float(g.sum()),float(h.sum()),int((early^late).sum()),
                      float(run.response.norm()),float(response.norm())],float)
    assert np.isfinite(metrics).all()
    return (after,selected),metrics


def projected(pair,axis):
    state,v=pair
    return tr.project(tr.row(state,axis)+v,axis)
