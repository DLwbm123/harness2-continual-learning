"""Global evidence stays separate from revisable workspaces. No task identity is read."""
from plan84 import BRANCH,ARMS
import math
import numpy as np
from context84 import read,writing
from decoder import (Selected,Job,check,prompt,ALPHABET,support,frozen,last_word,BATCH)
from scopes import Workspace,roster,find,install,Bank,code,reconstruct,fit
import torch


def fit_readout(x,y,k):
    return fit(x,code(y,k))


class Local:
    def __init__(self):
        self.bank=Bank()
        self.steps=0
        self.h=None

    def record(self,x,v,z,mask):
        assert len(x)>=8
        self.bank.add(x,mask,v)
        k=v.shape[1]
        delta=torch.bincount(z,minlength=k)
        self.h=delta if self.h is None else self.h+delta
        self.theta=torch.bincount(self.bank.winner,minlength=k)
        self.fixed=fit_readout(self.bank.x,self.bank.winner,k)
        self.revised=self.fixed if not self.steps else fit_readout(self.bank.x,reconstruct(self.bank,self.steps)[0],k)
        self.steps+=1


def vector(x,device):
    return torch.as_tensor(x,dtype=torch.long,device=device)


class Adaptive:
    def __init__(self,mode):
        self.mode=mode
        self.rooms=[]

    def before(self,raw,top):
        self.last=None
        if not self.rooms:
            return (np.full(len(raw),-1,dtype=np.int64),)*2
        self.anchored=torch.stack([b.theta for b in self.rooms]).cpu().numpy()
        frozen_counts=torch.stack([b.h for b in self.rooms]).cpu().numpy()
        route,best,self.last,self.odds=read(raw,top,frozen_counts,self.anchored)
        return route,best

    def after(self,x,v,z,mask,compatible,top):
        odds=None if self.last is None else self.odds
        if odds is None or odds<math.log(9.):
            self.rooms.append(Local())
            out=np.full(len(z),len(self.rooms),dtype=np.int64)
        else:
            out=writing(self.mode,self.last,self.anchored,compatible,top)
        dst=vector(out,x.device)
        sizes=np.bincount(out,minlength=len(self.rooms)+1)
        for j,room in enumerate(self.rooms,1):
            if sizes[j]:
                b=dst==j
                room.record(x[b],v[b],z[b],mask[b])
        stats=dict(n=len(self.rooms),odds=odds,written=sizes.tolist(),
                   archive=sum(b.bank.footprint() for b in self.rooms),
                   params=sum(b.revised.numel() for b in self.rooms),
                   hist=sum((b.h.numel()+b.theta.numel())*8 for b in self.rooms))
        return dst,stats


def emit(job,d,route,layers):
    op=Selected(job,layers,route)
    tokens=[]
    for a,b in zip(d["main"].split(BATCH),d["skip"].split(BATCH),strict=True):
        tokens.append(last_word(job,a,b,op(None,None,a.float()+b.float())))
    assert op.i==len(route)
    return torch.where(route<0,d["y"],torch.cat(tokens))


class Stream:
    def __init__(self):
        self.programs={m:Adaptive(m) for m in BRANCH}
        self.previous=[]
        self.global_bank=Bank()

    def before(self,job,d):
        x,z=d["x"],d["y"]
        if not self.previous:
            for a in self.programs.values():
                a.before(z,None)
            self.score=None
            self.top=None
            return (z[:,None].expand(-1,len(ARMS)),z.new_full((len(z),5),-1),None)
        self.score=x@self.fixed
        self.top=self.score.argmax(1).cpu().numpy()
        raw=z.cpu().numpy()
        gate=find(z,roster(self.previous))[0]
        selected={}
        for m,model in self.programs.items():
            route,best=model.before(raw,self.top)
            selected[m]=vector(route,x.device)
            if m=="mixture":
                dominant=vector(best,x.device)
        pick=selected["mixture"]
        active=pick>=0
        common=emit(job,d,torch.zeros_like(z),[self.fixed])
        result=dict(frozen=z)
        result["global"]=common
        result["old_shared"]=torch.where(gate>=0,common,z)
        result["old_local"]=emit(job,d,gate,[q.revised for q in self.previous])
        result["shared"]=torch.where(active,common,z)
        result["pooled"]=emit(job,d,torch.where(active,0,-1),[self.revised])
        work=self.programs["mixture"].rooms
        result["dominant"]=emit(job,d,dominant,[self.fixed]+[q.revised for q in work])
        result["fixed"]=emit(job,d,pick,[self.fixed]+[q.fixed for q in work])
        for m,model in self.programs.items():
            weights=[self.fixed]+[w.revised for w in model.rooms]
            result[m]=emit(job,d,selected[m],weights)
            if m=="mixture":
                check_head=Selected(job,weights,pick)
        flags=torch.stack([gate,dominant,*(selected[m] for m in BRANCH)],1)
        return torch.stack([result[a] for a in ARMS],1),flags,check_head

    def after(self,d,mask):
        x,v,z=d["x"],d["v"],d["y"]
        constrained=None
        if self.score is not None:
            constrained=self.score.masked_fill(~mask,-torch.inf).argmax(1).cpu().numpy()
        index=install(z,roster(self.previous))
        if index==len(self.previous):
            self.previous.append(Workspace())
        self.previous[index].record(x,v,z,mask)
        meta=dict(old=index)
        acted=[]
        for m,a in self.programs.items():
            ids,meta[m]=a.after(x,v,z,mask,constrained,self.top)
            acted.append(ids)
        full=self.global_bank
        full.add(x,mask,v)
        k=v.shape[1]
        self.fixed=fit_readout(full.x,full.winner,k)
        self.revised=fit_readout(full.x,reconstruct(full,int(full.dates[-1]))[0],k)
        meta.update(global_params=self.fixed.numel(),global_archive=full.footprint())
        return torch.stack(acted,1),meta
