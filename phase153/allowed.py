"""Set-valued first-event likelihood. All tensors are produced without reference states."""
import numpy as np
import torch
import torch.nn.functional as F


def supports(block):
    assert block.truth is None and (block.rr[:,2]<24).all()
    index=block.index
    present=block.observed
    turns=np.arange(index.shape[1])[None,:]
    question=(block.question[index]>=.8)&present
    lower=(question*turns).max(1)
    vote=block.group[index]%8
    positive=(vote==7)&(block.q[index]>=.8)&present&(turns>=lower[:,None])
    end=present.sum(1)-1
    upper=np.where(positive.any(1),positive.argmax(1),end)
    span=present&(turns>=lower[:,None])&(turns<=upper[:,None])
    allow=span&((vote!=0)|(lower==upper)[:,None])
    assert not (allow&~present).any()
    return allow,lower


class Censored:
    def __init__(self,block,device='cuda'):
        index=block.index
        allowed,lower=supports(block)
        self.d=block.rr[index[:,0],2]
        self.nd=len(np.unique(self.d))
        self.valid=torch.as_tensor(block.observed,device=device)
        self.allowed=torch.as_tensor(allowed,device=device)
        self.empty=~self.allowed.any(-1)
        self.safe=self.allowed.clone()
        self.safe[self.empty,0]=True
        self.lower=torch.as_tensor(lower,device=device)
        self.index=torch.as_tensor(index.clip(min=0),device=device)
        self.back=torch.as_tensor(block.back,device=device)
        self.turn=torch.as_tensor(block.turn,device=device)
        self.lengths=torch.where(self.empty,self.lower,
                     (self.allowed*torch.arange(1,1+index.shape[1],device=device)).amax(1))
        self.scale=self.lengths.sum().clamp_min(1)
        self.censor=(torch.arange(index.shape[1],device=device)[None,:]<self.lower[:,None])

    def terms(self,z):
        x=z[...,self.index]
        logsurvive=F.logsigmoid(-x)
        logfirst=F.logsigmoid(x)+F.pad(logsurvive[...,:-1].cumsum(-1),(1,0))
        gated=logfirst.masked_fill(~self.safe,-torch.inf)
        loss=torch.where(self.empty,-(logsurvive*self.censor).sum(-1),-gated.logsumexp(-1))
        return loss,gated

    def nll(self,z):
        return self.terms(z)[0].sum(-1)/self.scale

    def posterior(self,z):
        # For the risk objective, dL/dz is risk*sigmoid(z)-mass.
        _,logit=self.terms(z)
        mass=logit.softmax(-1)*(~self.empty)[...,None]
        risk=mass.flip(-1).cumsum(-1).flip(-1)+self.censor*self.empty[:,None]
        return mass[...,self.back,self.turn],risk[...,self.back,self.turn]

    def evaluate(self,z):
        x=(z[...,self.index]>0)&self.valid
        picked=x&(x.long().cumsum(-1)==1)
        ok=torch.where(self.empty,~(x&self.censor).any(-1),(picked&self.allowed).any(-1))
        loss=self.terms(z)[0]
        mask=torch.as_tensor(self.d>=20,device=z.device)
        assert self.nd==8 and self.d.min()==16 and self.d.max()==23
        nll=loss[...,mask].sum(-1)/self.lengths[mask].sum().clamp_min(1)
        right=torch.stack([ok[...,self.d==i].all(-1) for i in range(20,24)],-1)
        return torch.stack([nll,right.float().mean(-1)],-1)


def estimate(G,residual,curvature):
    """Whitened Gram eigensystem. Solve the unconstrained ridge problem, then clip."""
    assert G.ndim==2 and G.shape[0]==len(residual)==len(curvature)
    gram=G.T@(curvature[:,None]*G)
    live=gram.diagonal()>0
    beta=torch.zeros(G.shape[1],device=G.device,dtype=G.dtype)
    if not live.any():
        return beta,0.,0.
    h=gram[live][:,live]
    rhs=G[:,live].T@residual
    lam=h.diagonal().mean()
    val,u=torch.linalg.eigh((h+h.T)*.5)
    val=val.clamp_min(0)
    sol=u@((u.T@rhs)/(val+lam))
    assert torch.isfinite(sol).all()
    beta[live]=sol.clamp(0,1)
    return beta,float(lam),float((val/(val+lam)).sum())
