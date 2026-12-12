"""Use a common frozen pass and preserve both components for the original terminal operation."""
import sys
from design import stage,ARMS
from experiment import before
from exposure import Job,School,ALPHABET,prompt,support,initial_scores
from revision import cached_block
from engine import BATCH
import torch
import torch.nn.functional as F


def frozen(job,name,queries):
    raw,y=job.forward(name,queries)
    x,v=initial_scores(raw,job.u)
    return dict(x=x,v=v,y=torch.tensor(y,device=x.device),main=raw[0],skip=raw[1])


def compare(a,b):
    diff=(a["x"]-b["x"]).square().sum(1)
    return dict(n=len(diff),max=float(diff.max()),avg=float(diff.mean()),
                different=int((diff>0).sum()),choices=int((a["y"]!=b["y"]).sum()))


def source(job,menu,data):
    values=[]
    audit=[]
    qs=[]
    for t,b in enumerate(data):
        ask=[prompt(menu,r["text"]) for r in b]
        record=frozen(job,f"canonical_{t}",ask)
        prior=cached_block(stage(60),t,job.u.device)
        audit.append(compare(record,prior))
        del prior
        qs.extend(ask)
        values.append(record)
    return qs,{k:torch.cat([a[k] for a in values]) for k in values[0]},audit


def last_word(job,main,skip,offset):
    edited=(main.float()+offset).to(main.dtype)
    # Calling forward on this terminal norm bypasses the recording hooks of the full passage.
    normalized,_=job.model.norm.forward(edited,skip.clone())
    rows=job.model.head[1]
    native=F.linear(normalized,rows)
    order=torch.tensor(job.model.options,device=native.device).argsort()
    return order[native[:,order].argmax(1)]


def recover(job,state,d):
    direct,_=before(state,d["x"],d["v"],d["y"])
    if not len(state.r):
        return direct,direct
    tokens=[d["y"]]
    for a in ARMS[1:]:
        mod=state.offset(a,job)
        out=[]
        for main,skip in zip(d["main"].split(BATCH),d["skip"].split(BATCH),strict=True):
            h=main.float()+skip.float()
            offset=mod(None,None,h)
            out.append(last_word(job,main,skip,offset))
        tokens.append(torch.cat(out))
    return direct,torch.stack(tokens,1)


def actual(job,school,qs,raw,t):
    tokens=[raw]
    if not t:
        return raw[:,None].expand(-1,len(ARMS))
    for a in ARMS[1:]:
        mod=school.offset(a,job)
        feats,y=job.forward(f"native_{t}_{a}",qs,mod)
        tokens.append(torch.tensor(y,device=raw.device))
        del feats
    return torch.stack(tokens,1)
