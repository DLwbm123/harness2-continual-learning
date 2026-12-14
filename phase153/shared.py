"""Read only the previous frozen activation cache and its training-only weak signals."""
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(sys.argv[0]).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'trial153'),str(ROOT/'trial151')]
import model as m
import protocol as prior


def setup():
    assert torch.cuda.device_count()==1 and not (HERE/'complete.json').exists()
    assert not any((HERE/n).exists() for n in ['labels.json','local_ids.json','probe.npz','events.npz'])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cache=m.Cache()
    assert np.array_equal(cache.order,list(prior.orders()))
    groups=prior.load(ROOT/'trial131',False)
    plans=[prior.align(cache,group,c) for c,group in enumerate(groups)]
    return cache,groups,plans


def done(start,**fields):
    torch.cuda.synchronize()
    info=dict(seconds=time.time()-start,sealed=time.time(),peak=torch.cuda.max_memory_allocated(),
              gpu=os.environ['CUDA_VISIBLE_DEVICES'],**fields)
    assert str(info['gpu'])=='2'
    (HERE/'complete.json').write_text(json.dumps(info,indent=2)+'\n')


def write_group(c,**pack):
    for k,x in pack.items():
        assert np.isfinite(x).all(),k
    with open(HERE/f'out{c}.tmp','wb') as f:
        np.savez_compressed(f,**pack)
    (HERE/f'out{c}.tmp').replace(HERE/f'out{c}.npz')


def from_logits(z):
    return z[...,0]-z[...,1]


@torch.no_grad()
def margins(cache,state,idx,native=True,chunk=384):
    rows=[]
    for i in range(0,len(idx),chunk):
        q=cache.score(state,cache.batch(idx[i:i+chunk]),native)
        rows.append((from_logits(q) if native else q).cpu().numpy())
    return np.concatenate(rows,1)


def sigmoid(x):
    return 1./(1.+np.exp(-np.asarray(x,dtype=np.float64).clip(-60,60)))


def probe_metrics(z,p):
    # Block.probe_weight uses only the task timing and the teacher's question judgments.
    raw=sigmoid(z.T)
    cdf=1-np.cumprod(1-raw[p.index],axis=1)
    hard=np.maximum.accumulate((z.T>0)[p.index],axis=1)
    def risk(v):
        pred=v[p.back,p.turn]
        return ((pred-p.probe_y[:,None])**2*p.probe_weight[:,None]).sum(0)
    return np.stack([risk(cdf),risk(hard),risk(cdf>.5)],axis=1)


def fit_trace(cache,start,target,lr=.002,nstep=3):
    # Same optimizer and clipping per trajectory as stage 150, plus checkpoints.
    idx,p,w=target
    batch=cache.batch(idx)
    a,b=[x.detach().clone().requires_grad_() for x in start]
    opt=torch.optim.AdamW([a,b],lr=lr,weight_decay=.01,foreach=False)
    states=[]
    curve=[]
    for step in range(nstep+1):
        opt.zero_grad(set_to_none=True)
        z=cache.score((a,b),batch)
        loss=(F.binary_cross_entropy_with_logits(z,p.expand_as(z),reduction='none')*w).sum(-1)
        assert torch.isfinite(loss).all()
        curve.append(loss.detach().cpu().numpy())
        states.append((a.detach().clone(),b.detach().clone()))
        if step==nstep:
            break
        loss.sum().backward()
        with torch.no_grad():
            norm=(a.grad.square().sum((1,2,3))+b.grad.square().sum((1,2,3))).sqrt()
            scale=(1/(norm+1.e-6)).clamp_max(1.).view(-1,1,1,1)
            a.grad.mul_(scale)
            b.grad.mul_(scale)
        opt.step()
    return states,np.stack(curve)


def true_fit(normal,block,rows,events):
    idx,_,_=normal
    take=(rows[:,0]==block.rr[0,0])&(rows[:,1]==block.rr[0,1])
    assert np.array_equal(rows[take],block.rr[:,:6]) and (rows[:,2]<8).all()
    y=events[take]
    assert y.dtype==bool and (np.bincount(block.back,weights=y)==1).all()
    time_of=np.bincount(block.back,weights=y*block.turn)
    w=(block.turn<=time_of[block.back]).astype(float)
    return idx,prior.tensor(y),prior.tensor(w/w.sum())
