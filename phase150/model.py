"""Low-rank changes at the native last-token expert down projections."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F

E,R,H,I=8,4,2048,768
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'trial150'


def load(path):
    return torch.load(path,map_location='cuda',weights_only=True)


def initial():
    rng=torch.Generator(device='cuda').manual_seed(350)
    a=torch.randn(1,E,R,I,device='cuda',generator=rng)/np.sqrt(I)
    b=torch.zeros(1,E,H,R,device='cuda')
    return a,b


def cat(states):
    return tuple(torch.cat(v,dim=0) for v in zip(*states))


def at(state,k):
    return tuple(x[k:k+1] for x in state)


class Cache:
    def __init__(self):
        complete=json.loads((DATA/'complete.json').read_text())
        assert (DATA/'exit1').read_text().strip()=='0'
        with np.load(DATA/'index.npz',allow_pickle=False) as f:
            self.rr,self.history,self.order=f['rows'],f['history'],f['order']
        self.main,self.skip,self.ids,self.z=(torch.cat(v) for v in zip(*(load(DATA/p) for p in complete['parts'])))
        self.ids=self.ids.long()
        self.norm,self.head=load(DATA/'head.pt')
        self.u=self.norm.float()*(self.head[0].float()-self.head[1].float())
        assert len(self.rr)==len(self.main)==complete['n']
        self.active=None

    def choose(self,idx):
        counts=torch.bincount(self.ids[idx].flatten(),minlength=128)
        active=torch.argsort(counts,stable=True,descending=True)[:E]
        assert counts[active].min()>0
        if self.active is None or not torch.equal(self.active,active):
            mapping=torch.full((128,),E,dtype=torch.long,device='cuda')
            mapping[active]=torch.arange(E,device='cuda')
            loc=mapping[self.ids]
            n=len(self.rr)
            x=torch.zeros((E+1,n,I),device='cuda')
            hit=loc<E
            row=torch.arange(n,device='cuda')[:,None].expand_as(loc)
            x[loc[hit],row[hit]]=self.z[hit]
            self.x=x[:E]
            self.active=active
        return active.cpu().numpy()

    def batch(self,idx):
        return self.x[:,idx],self.main[idx].float(),self.skip[idx].float()

    def score(self,state,batch,native=False):
        x,m,h=batch
        a,b=state
        # z already includes the normalized route weight. Pool expert residuals
        # exactly once and add them to the native expert output before RMSNorm.
        low=torch.einsum('eni,beri->bner',x,a)
        change=torch.bmm(low.flatten(2),b.transpose(2,3).flatten(1,2))
        main=change+m
        if native:
            main=main.bfloat16().float()
        y=main+h
        y=y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1.e-6)
        if native:
            return F.linear((y.bfloat16()*self.norm).float(),self.head.float())
        return y@self.u

    @torch.no_grad()
    def predict(self,state,idx):
        pred=[]
        for start in range(0,len(idx),512):
            z=self.score(state,self.batch(idx[start:start+512]),True)
            assert torch.isfinite(z).all()
            pred.append(z[...,0]>z[...,1])
        return torch.cat(pred,dim=1).cpu().numpy()

    def train(self,start,target):
        idx,p,w=target
        batch=self.batch(idx)
        a,b=[x.detach().clone().requires_grad_() for x in start]
        opt=torch.optim.AdamW([a,b],lr=.002,weight_decay=.01,foreach=False)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            z=self.score((a,b),batch)
            loss=(F.binary_cross_entropy_with_logits(z,p.expand_as(z),reduction='none')*w).sum(-1)
            loss.sum().backward()
            # Clip each trajectory independently, including parallel shadow copies.
            with torch.no_grad():
                norm=(a.grad.square().sum((1,2,3))+b.grad.square().sum((1,2,3))).sqrt()
                scale=(1/(norm+1.e-6)).clamp_max(1.).view(-1,1,1,1)
                a.grad.mul_(scale)
                b.grad.mul_(scale)
            opt.step()
        assert torch.isfinite(loss).all()
        return a.detach(),b.detach()


def factor_svd(a,b):
    # Effective parameter SVD without forming a single dense 2048 x 768 matrix.
    qb,rb=np.linalg.qr(b)
    qa,ra=np.linalg.qr(a.swapaxes(-2,-1))
    u,s,v=np.linalg.svd(rb@ra.swapaxes(-2,-1),full_matrices=False)
    return qb@u,s,v@qa.swapaxes(-2,-1)


def cpu(state):
    return tuple(v[0].double().cpu().numpy() for v in state)


def difference(plain,taught):
    a,b=cpu(plain)
    ah,bh=cpu(taught)
    left,s,right=factor_svd(np.concatenate((ah,a),1),np.concatenate((bh,-b),2))
    assert np.isfinite(s).all()
    err=np.max(np.abs((left*s[:,None])@(right@a.transpose(0,2,1))-
                      (bh@(ah@a.transpose(0,2,1))-b@(a@a.transpose(0,2,1)))))
    assert err<1.e-7
    return left[:,:,:2],s,right[:,:2],float(err)


def corrections(state,dirs):
    # Two separate hypothetical rank-4 deployments per expert. Only the
    # affected expert is refactorized. Align right factors to avoid arbitrary
    # SVD sign flips causing unnecessary changes to later Adam trajectories.
    a,b=cpu(state)
    u,s,v,_=dirs
    a0=np.repeat(a,2,axis=0)
    b0=np.repeat(b,2,axis=0)
    a1=np.concatenate([a0,v.reshape(E*2,1,I)],1)
    b1=np.concatenate([b0,(u*s[:,None,:2]).transpose(0,2,1).reshape(E*2,H,1)],2)
    l,d,r=factor_svd(a1,b1)
    right=r[:,:R]
    left=l[:,:,:R]*d[:,None,:R]
    p,_,q=np.linalg.svd(a0@right.transpose(0,2,1),full_matrices=False)
    rotation=p@q
    aa=rotation@right
    bb=left@rotation.transpose(0,2,1)
    null=(s[:,:2].flatten()<=1.e-10)
    aa[null]=a0[null]
    bb[null]=b0[null]
    return tuple(torch.tensor(x,device='cuda',dtype=torch.float32) for x in (aa,bb))


def merge(state,dirs,take):
    take=np.asarray(take)
    assert take.shape==(E,) and np.isin(take,[-1,0,1]).all()
    ids=np.flatnonzero(take>=0)
    if len(ids)==0:
        return state
    result=tuple(v.clone() for v in state)
    for w,x in zip(result,corrections(state,dirs)):
        w[0,ids]=x[2*ids+take[ids]]
    return result


def shadows(plain,dirs):
    out=tuple(x.repeat(1+E*2,1,1,1) for x in plain)
    rows=torch.arange(E*2,device='cuda')
    for w,new in zip(out,corrections(plain,dirs)):
        w[1+rows,rows//2]=new
    return out
