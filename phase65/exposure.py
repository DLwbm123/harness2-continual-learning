"""Only use cross-version evidence close enough in the local history of each endpoint."""
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase60").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(60)))
from revision import (Job,ALPHABET,prompt,initial_scores,Offset,Direct,Apply,Bank,State,support)
from catalog import menu,canonical
from slow import decide

FIXED=("frozen","vote","full","anchor","mutual")
ROUTES=("switch","adaptive","median")
ARMS=(*FIXED,*ROUTES)


def check(d):
    assert set(d)=={"terms","train","tables","test"} and len(set(d["terms"]))==77
    assert len(d["tables"])==len(d["train"])==14
    assert all(len(a)==77 and len(set(a))==11 and all(a.count(i)==7 for i in range(11)) for a in d["tables"])
    assert len(d["test"])==924 and sum(map(len,d["train"]))==9048
    assert all(set(r)=={"text","receipt"} for b in d["train"] for r in b)
    assert len({canonical(t) for t in d["test"]+[r["text"] for b in d["train"] for r in b]})==9972
    return menu(d["terms"])


def radius(x,k=8):
    assert len(x)>k
    sims=x@x.T
    sims.fill_diagonal_(-torch.inf)
    return sims.topk(k,dim=1).values[:,-1].clone()


def pair(bank,r,i):
    near=bank.x[i]@bank.x.T
    near.masked_fill_(bank.dates[i,None]==bank.dates[None],-torch.inf)
    values,idx=near.topk(8,dim=1)
    assert torch.isfinite(values).all()
    full=decide(bank.mask,bank.dates,idx,bank.v[i],bank.mask[i])[0]
    keep=(values>=r[idx])&(values>=r[i,None])
    score=(bank.mask[idx]&keep[:,:,None]).sum(1).masked_fill(~bank.mask[i],-1)
    limited=bank.v[i].masked_fill(score!=score.amax(1,keepdim=True),-torch.inf).argmax(1)
    return torch.stack([full,limited,keep.sum(1)],1)


def candidates(bank,r):
    if int(bank.dates[-1])==0:
        return bank.winner,bank.winner,torch.zeros_like(bank.winner)
    ids=torch.arange(len(bank.x),device=bank.x.device)
    out=torch.cat([pair(bank,r,i) for i in ids.split(512)])
    return out.unbind(1)


class Handoff(Offset):
    def __init__(self,archive,r,w,job):
        nn.Module.__init__(self)
        self.archive,self.r,self.w=archive,r,w
        self.u,self.b=job.u,job.b
        self.take=[]

    def forward(self,ids,z,h):
        x=F.normalize(h)
        strength,idx=(x@self.archive.T).topk(8,dim=1)
        trusted=(strength>=self.r[idx]).sum(1)>=2
        self.take.extend(trusted.tolist())
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        delta=((x@self.w)*rms-h@self.u.T)@self.b
        return torch.where(trusted[:,None],delta,0.)


class School:
    def __init__(self,job):
        self.bank=Bank()
        self.r=job.u.new_empty(0)
        self.fit={a:State(job.u.shape[1],job.u.shape[0],job.u.device) for a in ("full","anchor","mutual")}

    def after(self,x,v,mask):
        self.r=torch.cat([self.r,radius(x)])
        self.bank.add(x,mask,v)
        full,local,hits=candidates(self.bank,self.r)
        targets=dict(full=full,anchor=self.bank.winner,mutual=local)
        cost={a:self.fit[a].apply(self.bank,y,"full") for a,y in targets.items()}
        return cost,targets,hits

    def offset(self,a,job):
        if a=="frozen" or not len(self.r):
            return None
        if a=="vote":
            return Apply(self.bank,"vote",job)
        if a in self.fit:
            return Direct(job,self.fit[a].w)
        assert a in ROUTES
        r=self.r if a!="median" else self.r.median().expand_as(self.r)
        w=self.fit["full" if a=="switch" else "mutual"].w
        return Handoff(self.bank.x,r,w,job)
