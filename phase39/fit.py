"""Fit a low-rank change in the native output direction without trajectory RL."""
import math
import torch
from torch import nn


def base_state(feats):
    return feats[0].float()+feats[1].float()


def design(feats,active):
    ids,z=feats[2],feats[3]
    lookup=torch.full((128,),len(active),device=ids.device,dtype=torch.long)
    lookup[active]=torch.arange(len(active),device=ids.device)
    x=torch.zeros((len(ids),len(active)+1,z.size(-1)),device=ids.device)
    x[torch.arange(len(ids),device=ids.device)[:,None],lookup[ids]]=z
    return x[:,:-1].flatten(1).contiguous()


class Residual(nn.Module):
    def __init__(self,a,b):
        super().__init__()
        self.register_buffer("a",a)
        self.register_buffer("b",b)

    def forward(self,ids,z):
        return (self.a[ids]*z.float()).sum((1,2))[:,None]*self.b


@torch.no_grad()
def solve(feats,head,positive,pooled=False):
    norm,rows=head
    u=norm.float()*(rows[0].float()-rows[1].float())
    b=u/u.square().sum()
    h=base_state(feats)
    rms=(h.square().mean(1)+1e-6).sqrt()
    target=rms*(positive.float()*2-1)*math.log(9.)-h@u
    active=feats[2].unique()
    x=h if pooled else design(feats,active)
    gram=x@x.T
    reg=gram.diagonal().mean()*.01
    gram.diagonal().add_(reg)
    beta=torch.cholesky_solve(target[:,None],torch.linalg.cholesky(gram))
    linear=(x.T@beta).squeeze(1)
    assert torch.isfinite(linear).all()
    info={"rows":len(x),"columns":x.shape[1],"lambda":float(reg),
          "active":len(active),"mean_abs_residual":float((x@linear-target).abs().mean())}
    if pooled:
        return (linear,b),info
    a=torch.zeros((128,768),device=x.device)
    a[active]=linear.view(len(active),768)
    return Residual(a,b),info


def scores(feats,head,model):
    from adapter import logits,select
    with torch.no_grad():
        out=[]
        for i in range(0,len(feats[0]),64):
            local=select(feats,slice(i,i+64))
            if isinstance(model,tuple):
                a,b=model
                delta=(base_state(local)@a)[:,None]*b
                alt=((local[0].float()+delta).to(local[0].dtype),*local[1:])
                y=logits(alt,head)
            else:
                y=logits(local,head,model)
            out.extend((y[:,0]>y[:,1]).tolist())
        return out
