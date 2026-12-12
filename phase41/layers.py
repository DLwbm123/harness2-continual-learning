"""Shared and routed rank-one residuals fit in the native two-token direction."""
from pathlib import Path
import sys
import math

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def phase(n):
    return ROOT/(("phase" if (ROOT/"phase35").exists() else "trial")+str(n))

sys.path.extend(str(phase(n)) for n in (35,39))
from adapter import ExpertDelta,select,logits
from engine import Native
from fit import design,base_state
import torch
from torch import nn


class Offset(nn.Module):
    def __init__(self,a,c,b):
        super().__init__()
        self.register_buffer("a",a)
        self.register_buffer("c",c)
        self.register_buffer("b",b)

    def forward(self,ids,z,h):
        m=(self.a[ids]*z.float()).sum((1,2))+h@self.c
        return m[:,None]*self.b


class Runtime(Native):
    """Inject on the last-token path before fused residual addition and RMSNorm."""
    def on_experts(self,layer,args,output):
        if isinstance(self.adapter,Offset):
            self.main=output[self.ends].clone()
            return output
        return super().on_experts(layer,args,output)

    def on_norm(self,layer,args):
        super().on_norm(layer,args)
        if isinstance(self.adapter,Offset):
            h=self.main.float()+self.skip.float()
            residual=self.adapter(self.ids,self.z,h)
            args[0][self.ends]=(self.main.float()+residual).to(self.main.dtype)


class Syntax:
    def __init__(self,tok):
        self.original=tok
        self.suffix=tok.encode('{"rule":',add_special_tokens=False)

    def apply_chat_template(self,*args,**kwargs):
        return self.original.apply_chat_template(*args,**kwargs)+self.suffix


@torch.no_grad()
def solve(feats,head,target,mode):
    norm,rows=head
    u=norm.float()*(rows[0].float()-rows[1].float())
    b=u/u.square().sum()
    h=base_state(feats)
    rhs=(h.square().mean(1)+1e-6).sqrt()*(target.float()*2-1)*math.log(9)-h@u
    active=feats[2].unique()
    blocks={}
    if mode in ("shared","joint"):
        blocks["shared"]=h
    if mode in ("expert","joint"):
        blocks["expert"]=design(feats,active)
    scales={name:torch.sqrt(x.square().sum(1).mean()*len(blocks)) for name,x in blocks.items()}
    mats={k:x/scales[k] for k,x in blocks.items()}
    gram=sum(x@x.T for x in mats.values())
    reg=gram.diagonal().mean()*.01
    gram.diagonal().add_(reg)
    beta=torch.cholesky_solve(rhs[:,None],torch.linalg.cholesky(gram)).squeeze(1)
    a=torch.zeros((128,768),device=h.device)
    c=torch.zeros_like(b)
    if "expert" in mats:
        a[active]=((mats["expert"].T@beta)/scales["expert"]).view(len(active),768)
    if "shared" in mats:
        c=(mats["shared"].T@beta)/scales["shared"]
    assert torch.isfinite(a).all() and torch.isfinite(c).all()
    return Offset(a,c,b)


@torch.no_grad()
def cached(feats,head,model):
    results=[]
    for i in range(0,len(feats[0]),64):
        x=select(feats,slice(i,i+64))
        if isinstance(model,Offset):
            z=model(x[2],x[3],base_state(x))
            new=((x[0].float()+z).to(x[0].dtype),*x[1:])
            y=logits(new,head)
        else:
            y=logits(x,head,model)
        assert torch.isfinite(y).all()
        results.extend((y[:,0]>y[:,1]).tolist())
    return results
