"""Separate fitting a semantic score from cancelling the fixed vocabulary score."""
from pathlib import Path
import sys
import math
import torch
import torch.nn.functional as F
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase59").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(59)))
from slow import (Bank,Apply,Change,Job,Offset,ALPHABET,prompt,initial_scores,check,support,
                  Moments,residual)

PARAM=("residual","fixed","current","revise","full")
ARMS=("frozen","vote",*PARAM)


def code(y,k=77):
    return math.log(9*(k-1))*(F.one_hot(y,num_classes=k).float()-1./k)


class Direct(Offset):
    """Replace only these k vocabulary scores, before residual addition and RMSNorm."""
    def __init__(self,job,w):
        nn.Module.__init__(self)
        self.w=w
        self.b=job.b
        self.u=job.u
        self.pred=[]

    def forward(self,ids,z,h):
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        score=F.normalize(h)@self.w
        self.pred.extend(score.argmax(1).tolist())
        return (score*rms-h@self.u.T)@self.b


class State(Moments):
    def __init__(self,n,k,device):
        super().__init__(n,k,device)
        self.old=torch.zeros(0,dtype=torch.long,device=device)
        self.active=False

    def apply(self,bank,y,mode):
        assert len(y)==len(bank.x) and len(y)>=len(self.old)
        prev=F.pad(self.old,(0,len(y)-len(self.old)),value=-1)
        revised=y!=prev
        for target,sign in ((prev,-1),(y,1)):
            idx=revised&(target>=0)
            if not idx.any():
                continue
            rhs=residual(bank.v[idx],target[idx]) if mode=="residual" else code(target[idx])
            self.add(bank.x[idx],rhs,torch.full_like(target[idx],sign))
        self.old=y.clone()
        self.active=bool((y>=0).any())
        if self.active and revised.any():
            self.fit()
        if not self.active:
            self.w.zero_()
        return dict(installed=int(((prev<0)&(y>=0)).sum()),
                    withdrawn=int(((prev>=0)&(y<0)).sum()),
                    changed=int(((prev>=0)&(y>=0)&revised).sum()),
                    active=int((y>=0).sum()))

    def audit(self,bank):
        use=self.old>=0
        fresh=Moments(*self.w.shape,self.w.device)
        fresh.add(bank.x[use],code(self.old[use]))
        diff=float((fresh.fit()-self.w).abs().max())
        assert diff<2.e-5,diff
        return diff


def reconstruct(bank,t):
    if t==0:
        return bank.winner,torch.zeros_like(bank.winner,dtype=torch.bool)
    answers=[bank.revisit(i) for i in torch.arange(len(bank.x),device=bank.x.device).split(512)]
    y,ok=[torch.cat(p) for p in zip(*answers)]
    assert (bank.mask.gather(1,y[:,None])).all()
    return y,ok


def cache_block(where,t,x,v,y,feats):
    ids,z=feats[2:4]
    assert ids.shape==(len(x),8) and z.shape==(len(x),8,768)
    assert torch.isfinite(z).all() and ids.min()>=0 and ids.max()<128
    record=dict(t=t,x=x.cpu(),v=v.cpu(),y=torch.tensor(y),ids=ids.byte().cpu(),z=z.float().cpu())
    name=where/f"block{t}.pt"
    assert not name.exists()
    torch.save(record,name)
    return name.stat().st_size


def cached_block(where,t,device):
    d=torch.load(where/f"block{t}.pt",map_location=device,weights_only=True)
    assert d["t"]==t and set(d)=={"t","x","v","y","ids","z"}
    return d
