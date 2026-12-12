"""Only selected teachers enter the temporary regression. One row-specific head at the terminal position."""
import time
from design89 import VIEWS
from clocks import risk,timeline,Job,Binary,initial_scores,Moments
from intervals import Offset,posterior
from engine import BATCH
import torch
from torch.nn import functional as F
from torch import nn


def stamp():
    torch.cuda.synchronize()
    return time.monotonic()


class Slow:
    def __init__(self,job):
        self.model={k:Moments(job.u.shape[1],1,job.u.device) for k in VIEWS}

    def fit(self,history,indices):
        scores=torch.cat(history["long"])
        ids,ok=timeline(indices,scores.device)
        y,w=risk(ids,ok,posterior(scores,ok,ids))
        for key,m in self.model.items():
            x=torch.cat(history[key])
            assert len(scores)==len(x)
            m.add(x,y,w)
            m.fit(.01)
        return dict(items=len(scores),fields=len(ids),mass=float(w.sum()))


def compute(x,prior,selected,gap,groups):
    w=prior[:,0]
    weights=w.expand(len(x),-1).clone()
    if not selected:
        return weights
    chosen=torch.as_tensor(selected,device=x.device)
    target=gap.sigmoid().clamp(.01,.99)
    assert len(selected)==len(target)
    g=torch.as_tensor(groups,device=x.device)
    assert len(g)==len(x)
    for key in g[chosen].unique().tolist():
        loc=g[chosen]==key
        dx=x[chosen[loc]].double()
        residual=target[loc].double()-dx@w.double()
        system=dx@dx.T
        system.diagonal().add_(.01)
        coeff=torch.cholesky_solve(residual[:,None],torch.linalg.cholesky(system))
        delta=(dx.T@coeff).flatten().float()
        weights[g==key]=w+delta
    assert weights.isfinite().all()
    return weights


class FieldHead(Offset):
    def __init__(self,job,weights):
        nn.Module.__init__(self)
        self.u,self.b=job.u,job.b
        self.weights=weights
        self.i=0

    def forward(self,ids,z,h):
        w=self.weights[self.i:self.i+len(h)]
        self.i+=len(h)
        assert len(w)==len(h)
        gap=10.*((F.normalize(h)*w).sum(1)-.5)
        wanted=torch.stack((gap/2,-gap/2),1)
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        return (wanted*rms-h@self.u.T)@self.b


def emit(job,base,weights,selected,full,groups,shared=False):
    layer=FieldHead(job,weights)
    y=[]
    native_order=torch.tensor(job.model.options,device=job.u.device).argsort()
    for a,b in zip(base["main"].split(BATCH),base["skip"].split(BATCH),strict=True):
        change=layer(None,None,a.float()+b.float())
        updated=(a.float()+change).to(a.dtype)
        norm,_=job.model.norm.forward(updated,b.clone())
        token=F.linear(norm,job.model.head[1])
        y.extend(native_order[token[:,native_order].argmax(1)].tolist())
    assert layer.i==len(base["y"])
    observed={groups[j] for j in selected}
    for j,g in enumerate(groups):
        if (not shared and g not in observed) or not selected:
            y[j]=base["y"][j]
    for j,t in zip(selected,full,strict=True):
        y[j]=t
    return y
