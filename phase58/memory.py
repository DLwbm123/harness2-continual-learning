"""An external store whose historical receipts are interpreted under their original queue map."""
import sys
from pathlib import Path
import torch
import math
from torch import nn
import torch.nn.functional as F
from catalog import HERE,ROOT,ALPHABET,prompt,menu,canonical
sys.path.insert(0,str(ROOT/("phase56" if (ROOT/"phase56").is_dir() else "trial56")))
from policy import Job,heads,features,Change,base_state,Offset

ARMS=("frozen","vote","hard","evidence")


def support(receipts,table,device):
    table=torch.tensor(table,device=device)
    truth=torch.tensor(receipts,device=device)
    c=table.unsqueeze(0)==truth.unsqueeze(1)
    assert (c.sum(1)==7).all()
    return c


class Archive:
    def __init__(self):
        self.x=None
        self.mask=None
        self.winner=None

    def add(self,x,ok,z):
        assert len(x)==len(ok)==len(z)
        w=z.masked_fill(~ok,-torch.inf).argmax(1)
        if self.x is None:
            self.x=x
            self.mask=ok
            self.winner=w
        else:
            self.x=torch.cat([self.x,x])
            self.mask=torch.cat([self.mask,ok])
            self.winner=torch.cat([self.winner,w])
        return w

    def neighbors(self,x):
        if self.x is None:
            return None
        return (x@self.x.T).topk(min(8,len(self.x)),dim=1).indices

    def score(self,index,mode):
        if mode=="hard":
            support=F.one_hot(self.winner[index],num_classes=77).float()
        else:
            support=self.mask[index].float()
        if mode=="vote":
            return support.sum(1)/7.
        assert mode in ("hard","evidence")
        w=math.log(12.)/torch.arange(1,index.shape[1]+1,device=index.device)
        return (support*w[None,:,None]).sum(1)

    def size(self):
        return sum(t.numel()*t.element_size() for t in (self.mask,self.x,self.winner))


class Apply(Offset):
    """Use the observed activations at the decision, never the intended model answer."""
    def __init__(self,bank,mode,job):
        nn.Module.__init__(self)
        self.bank,self.mode=bank,mode
        self.u,self.b=job.u,job.b
        self.indices=[]
        self.trace=[]

    def forward(self,ids,z,h):
        rms=(h.square().mean(1)+1.e-6).sqrt()
        v=h@self.u.T/rms[:,None]
        idx=self.bank.neighbors(F.normalize(h.float()))
        self.indices.append(idx.tolist())
        score=self.bank.score(idx,self.mode)
        if self.mode=="vote":
            best=v.masked_fill(score!=score.amax(1,keepdim=True),-torch.inf).argmax(1)
            score=F.one_hot(best,num_classes=77).float()*5.-v
        self.trace.extend((score+v).argmax(1).tolist())
        return (score@self.b)*rms[:,None]


def check(data):
    assert len(data["terms"])==len(set(data["terms"]))==77
    assert len(data["train"])==len(data["tables"])==7
    all_text=[canonical(r["text"]) for block in data["train"] for r in block]+list(map(canonical,data["test"]))
    assert len(all_text)==len(set(all_text))==9972
    assert len(data["test"])==924
    assert all(set(r)=={"text","receipt"} for block in data["train"] for r in block)
    return menu(data["terms"])


def initial_scores(feats,u):
    h=base_state(feats)
    return F.normalize(h),h@u.T/(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
