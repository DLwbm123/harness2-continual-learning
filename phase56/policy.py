"""Native multi-choice low-rank edits and identifiable weak supervision."""
from pathlib import Path
from collections import Counter
import sys
import torch
from torch import nn
import math
import time
import json
from rules import LETTERS,allowed

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def phase(n):
    return ROOT/(("phase" if (ROOT/"phase53").is_dir() else "trial")+str(n))
sys.path.insert(0,str(phase(53)))
from core import Runtime,Offset,base_state


def heads(head):
    norm,rows=head
    u=rows.float()*norm.float()
    b=torch.linalg.solve(u.double()@u.double().T,u.double()).float()
    assert (b@u.T-torch.eye(len(u),device=b.device)).abs().max()<1.e-4
    return u,b


def features(feats,u):
    h=base_state(feats)
    rms=(h.square().mean(-1)+1e-6).sqrt()
    x=h/rms[:,None]
    return x/math.sqrt(h.shape[1]),x@u.T


def correction(z,mask,mode):
    assert mask.any(1).all() and (~mask).any(1).all()
    supported=z.masked_fill(~mask,-torch.inf)
    if mode=="uniform":
        n=mask.sum(1,keepdim=True)
        p=torch.where(mask,.9/n,.1/(z.size(1)-n))
        target=torch.log(p)-z
    else:
        if mode=="hard":
            mask=torch.zeros_like(mask).scatter_(1,supported.argmax(1,keepdim=True),True)
        else:
            assert mode=="set"
        logodds=z.masked_fill(~mask,-torch.inf).logsumexp(1)-z.masked_fill(mask,-torch.inf).logsumexp(1)
        target=mask.float()*(math.log(9.)-logodds).clamp_min(0.)[:,None]
    return target-target.mean(1,keepdim=True)


def fit(x,rhs,reg=.01):
    xd,yd=x.double(),rhs.double()
    if len(xd)<=xd.size(1):
        a=xd@xd.T
        a.diagonal().add_(reg)
        w=xd.T@torch.cholesky_solve(yd,torch.linalg.cholesky(a))
    else:
        a=xd.T@xd
        a.diagonal().add_(reg)
        w=torch.cholesky_solve(xd.T@yd,torch.linalg.cholesky(a))
    assert torch.isfinite(w).all()
    return w.float()


class Change(Offset):
    def __init__(self,w,b):
        nn.Module.__init__(self)
        self.w=w
        self.b=b

    def forward(self,ids,z,h):
        return ((h@self.w)/math.sqrt(h.shape[-1]))@self.b


class Job:
    def __init__(self,dest=HERE,alphabet=LETTERS):
        self.start=time.monotonic()
        self.dest=dest
        assert not (self.dest/"labels.json").exists()
        self.model=Runtime(answers=tuple(alphabet))
        self.u,self.b=heads(self.model.head)
        self.alphabet=alphabet
        assert [self.model.tok.decode([v]) for v in self.model.options]==list(alphabet)
        self.cost=dict(parts=[])

    def forward(self,name,qs,adapter=None):
        t=time.monotonic()
        print("reading",name,len(qs),flush=True)
        feats,z,y=self.model.collect(qs,adapter,progress=2048)
        assert torch.isfinite(z).all()
        n=sum(len(self.model.tok.apply_chat_template([dict(role="user",content=q)],
                  tokenize=True,add_generation_prompt=True)) for q in qs)
        self.cost["parts"].append(dict(name=name,n=len(qs),tokens=n,seconds=time.monotonic()-t))
        return feats,y.tolist()

    def end(self,rows):
        (self.dest/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(',',':'))+"\n" for r in rows))
        self.cost.update(seconds=time.monotonic()-self.start,peak=torch.cuda.max_memory_allocated())
        (self.dest/"complete.json").write_text(json.dumps(self.cost,indent=2)+"\n")
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
