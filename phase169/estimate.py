"""Estimate cross-operation effects of a candidate expert write using training-only probes."""
import numpy as np
import torch
from torch.nn import functional as F
import transport as tr

RIDGES = np.asarray([0, 1/16, 1/4, 1, 4, 16, 64], np.float64)


def optimize(target, retained):
    """Small box-constrained quadratic proposals. The no-write baseline is feasible."""
    def normalize(x):
        a,h=x
        scale=max(np.linalg.norm(a),np.linalg.norm(h),1.e-15)
        return a/scale,h/scale
    a,h=normalize(target)
    r,v=normalize(retained)
    live=(np.diag(h)>0)|(np.diag(v)>0)
    if not live.any():
        return np.zeros((2,8)),np.zeros(4)
    lam=max(np.diag(h)[live].mean(),1.e-7)
    h=h+np.eye(len(a))*lam
    dual=RIDGES[:,None]
    mat=h[None,:,:]+dual[:,:,None]*v
    rhs=a[None,:]+dual*r
    step=1./np.maximum(np.linalg.eigvalsh(mat)[:,-1:],1.e-10)
    b=np.zeros_like(rhs)
    for _ in range(48):
        b=np.clip(b+step*(rhs-(mat@b[:,:,None])[:,:,0]),0,1)
    b=np.vstack([np.zeros_like(a),b,live.astype(float)])
    # If the ray crosses the retention boundary, also consider its last feasible point.
    lin=b@r
    quad=.5*((b@v)*b).sum(1)
    scale=np.clip(lin/np.maximum(quad,1.e-15),0,1)
    b=np.vstack([b,scale[:,None]*b])
    utility=b@a-.5*((b@h)*b).sum(1)
    stability=b@r-.5*((b@v)*b).sum(1)
    k=int(np.argmax(np.where(stability>=-1.e-10,utility,-np.inf)))
    assert utility[k]>=-1.e-10
    return b[k].reshape(2,8),np.array([utility[k],stability[k],np.linalg.norm(b[k]),lam])


def snapshot(states,cache):
    c=tr.discriminant(cache)
    origin,full,delta,err=tr.contribution(states,c)
    model=tr.project(origin,c)
    return model,origin,delta,c


def view(cache,params,idx):
    base,origin,delta,c=params
    x,m,skip=cache.batch(idx)
    a,b=base
    z=cache.score(base,(x,m,skip))[0].double()
    low=torch.einsum('eni,eri->ner',x,a[0])
    edit=torch.einsum('ner,ehr->nh',low,b[0])
    rms=((m+edit+skip).double().square().mean(1)+1.e-6).sqrt()
    impact=torch.einsum('eni,sei->nse',x.double(),delta).flatten(1)/rms[:,None]
    return z,impact


def moments(delta,grad,weight):
    return delta.T@grad,delta.T@(delta*weight[:,None])


def average(blocks):
    return tuple(torch.stack(a).mean(0).cpu().numpy() for a in zip(*blocks))


def intervention(cache,params,index):
    z,g=view(cache,params,index)
    m=(z[::2]-z[1::2])/2
    d=(g[::2]-g[1::2])/2
    p=m.sigmoid()
    return moments(d,(1-p)/len(m),p*(1-p)/len(m))


def retention(cache,params,records):
    blocks=[]
    for idx,obj in records:
        z,g=view(cache,params,idx)
        mass,risk=obj.posterior(z)
        keep=cache.rr[idx,2]<20
        p=z.sigmoid()
        size=risk[keep].sum().clamp_min(1.)
        blocks.append(moments(g[keep],(mass-p*risk)[keep]/size,(p*(1-p)*risk)[keep]/size))
    return average(blocks)


def apply(params,beta):
    base,origin,delta,c=params
    w=torch.as_tensor(beta,device=delta.device)
    return tr.project(origin+(w[:,:,None]*delta).sum(0),c)


def score(cache,state,idx):
    out=cache.score(state,cache.batch(idx),True)
    return (out[...,0]-out[...,1]).double()


def validate(cache,states,probes,paired):
    """Each row is a candidate. Check evidence and retention separately."""
    values=[]
    for idx,obj in probes[:6]:
        z=score(cache,states,idx)
        values.append(obj.evaluate(z))
    retention=torch.stack(values).mean(0)
    result=[]
    for idx in paired:
        z=score(cache,states,idx)
        m=(z[:,::2]-z[:,1::2])/2
        hard=(z[:,::2]>0)&(z[:,1::2]<=0)
        result.append(torch.stack([F.logsigmoid(m).mean(1),hard.double().mean(1)],-1))
    return torch.cat([torch.stack(result).mean(0),retention],1).cpu().numpy()


def calibrate(cache,base,taught,probes):
    idx=np.concatenate([i[cache.rr[i,2]<20] for i,_ in probes])
    z,y=score(cache,tuple(torch.cat(q) for q in zip(base,taught)),idx).cpu().numpy()
    if np.array_equal(z,y):
        return np.array([0.,1.,0.])
    offset=(y-z).mean()
    slope=max(.01,((z-z.mean())@(y-y.mean()))/max(1.e-10,((z-z.mean())**2).sum()))
    return np.array([offset,slope,y.mean()-slope*z.mean()])


@torch.no_grad()
def decide(cache,frames,probes,pairids,legacy):
    p,f,_,_,s,g=legacy
    final=frames[-1]
    retention_fit=retention(cache,final,probes[:6])
    train=[a for a,b in pairids]
    held=[b for a,b in pairids]
    at_end=[intervention(cache,final,k) for k in train]
    temporal=[intervention(cache,fr,train[j]) for j in range(2) for fr in frames[j:j+2]]
    results=[optimize(average(v),retention_fit) for v in (at_end,temporal)]
    weights,diagnostic=[np.stack(q) for q in zip(*results)]
    single,delayed=[apply(final,v) for v in weights]
    validation=validate(cache,tuple(torch.cat(q) for q in zip(p,f,s,single,delayed)),probes,held)
    diff=validation-validation[:1]
    valid=(diff[:,0]>1.e-10)&(diff[:,2]<=1.e-10)
    states=[p,f,s,g,s if valid[2] else p,single,delayed,delayed if valid[4] else p]
    affine=calibrate(cache,p,delayed,probes)
    return states,dict(weights=weights,diagnostic=diagnostic,validation=validation,affine=affine,valid=valid)
