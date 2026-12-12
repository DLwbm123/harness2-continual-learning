"""Per-method training and inference states. Neither the query selector nor the solver sees gold answers."""
from setup80 import stage,LIMITED
from credit import allocate
import sys
import time
import math
import torch
import torch.nn.functional as F
sys.path.insert(0,str(stage(68)))
from geometry import root,solve
sys.path.append(str(stage(77)))
from regret import (Job,Bank,reconstruct,Direct,ALPHABET,BANK,prompt,menu,brief,
                    bank_menu,initial_scores,assign)


def project(w):
    if w is None:
        return None
    return (w-w.mean(1,keepdim=True))*math.log(9.*(w.shape[1]-1))


def passage(job,name,queries,w):
    edit=Direct(job,project(w)) if w is not None else None
    original,words=job.forward(name,queries,edit)
    x,v=initial_scores(original,job.u)
    return dict(x=x,v=v,words=words)


def rank(x,w):
    values=(x@w).topk(2,dim=1).values
    gap=values[:,0]-values[:,1]
    selected=gap.argsort(stable=True)[:len(x)//5].sort().values
    return selected,gap.tolist()


def stamp(x):
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return time.monotonic()


class Policy:
    def __init__(self,name):
        self.strategy=name
        self.bank=Bank()
        self.feature=[]
        self.table=[]
        self.feedback=[]
        self.queries=[]
        self.history=[]
        self.masks=[]
        self.long=self.short=None

    def learn(self,t,long,x,selected,feedback):
        tick=stamp(long["x"])
        assert len(self.table)==t
        device=long["x"].device
        k=long["v"].shape[1]
        ng=11 if k==77 else 10
        table=torch.tensor(feedback["table"],device=device)
        receipts=torch.tensor(feedback["receipts"],device=device)
        allowed=table[None]==receipts[:,None]
        self.table.append(table)
        assert (allowed.sum(1)==k//ng).all() and allowed.shape[1]==k
        assert len(selected)==len(long["x"])==len(torch.unique(selected))
        self.bank.add(long["x"],allowed[selected],long["v"])
        old=self.bank.winner
        chosen=old if self.strategy=="keep" else reconstruct(self.bank,t)[0]
        info=dict(proposed=int((old!=chosen).sum()),high=0,mass=0.,allocate=0.)
        if self.strategy=="all":
            assert x is None and len(selected)==len(receipts)
            self.long=solve(self.bank.x,F.one_hot(chosen,k),root(self.bank.x))
        else:
            assert len(x)==len(receipts)
            self.feature.append(x)
            self.feedback.append(receipts)
            self.masks.append(allowed)
            self.history.append(torch.full_like(receipts,t))
            self.queries.append(torch.zeros_like(receipts,dtype=torch.bool).scatter_(0,selected,True))
            used=torch.cat(self.queries)
            samples=torch.cat(self.feature)
            mask=torch.cat(self.masks)
            assert int(used.sum())==len(old)
            if self.strategy in ("rewrite","keep") or not t:
                target=F.one_hot(chosen,k).double()
                info["high"]=info["proposed"]
                info["mass"]=float(info["high"])
            else:
                before=stamp(x)
                target,parts=allocate(samples[used],samples[~used],old,chosen,
                                      torch.cat(self.history)[~used],torch.stack(self.table),
                                      torch.cat(self.feedback)[~used],k,ng,self.strategy)
                info.update(parts,allocate=stamp(x)-before)
            self.long=solve(self.bank.x,target,root(self.bank.x))
            if not t:
                self.short=solve(samples,target,root(samples))
            else:
                local=solve(samples[used],target,root(samples[used]))
                guess=(samples@local).masked_fill(~mask,-torch.inf).argmax(1)
                merged=F.one_hot(guess,k).float()
                merged[used]=target.float()
                self.short=solve(samples,merged,root(samples))
        saved=self.table+self.feature+self.feedback+self.masks+self.history+self.queries
        size=self.bank.footprint()+sum(u.numel()*u.element_size() for u in saved)
        info.update(learn=stamp(long["x"])-tick,retained=len(old),archive=size,
                    params=self.long.numel()+(self.short.numel() if self.short is not None else 0))
        return info


def request(job,policy,name,t,longs,shorts):
    all_ids=torch.arange(len(longs),device=job.u.device)
    selections={"all":all_ids}
    cold=t==0
    first={}
    packets={}
    gaps={}
    overhead={}
    if cold:
        common=passage(job,name+"_short",shorts,None)
        every=passage(job,name+"_all",longs,None)
        packets={a:every for a in policy}
        for a in LIMITED:
            selections[a]=all_ids
            first[a]=common
            gaps[a]=[None]*len(longs)
            overhead[a]=0.
    else:
        for a in LIMITED:
            short=passage(job,name+"_"+a+"_short",shorts,policy[a].short)
            first[a]=short
            tick=stamp(short["x"])
            selections[a],gaps[a]=rank(short["x"],policy[a].short)
            overhead[a]=stamp(short["x"])-tick
        # All restricted choices are sealed before any long pass. Each method sees only its authorised rows.
        for a in LIMITED:
            qs=[longs[i] for i in selections[a].tolist()]
            packets[a]=passage(job,name+"_"+a+"_extra",qs,policy[a].long)
        packets["all"]=passage(job,name+"_all",longs,policy["all"].long)
    predictions=[packets["all"]["words"]]
    selected=[0]*len(longs)
    for j,a in enumerate(LIMITED):
        ans=first[a]["words"].copy()
        for i,r in zip(selections[a].tolist(),packets[a]["words"],strict=True):
            ans[i]=r
            selected[i]|=1<<j
        predictions.append(ans)
    rows=[[mask,*p,*g,*s] for mask,p,g,s in zip(selected,zip(*predictions,strict=True),
          zip(*gaps.values(),strict=True),zip(*(first[a]["words"] for a in LIMITED),strict=True),strict=True)]
    def after(feedback):
        out={}
        for a,rule in policy.items():
            short=None if a=="all" else first[a]["x"]
            out[a]=rule.learn(t,packets[a],short,selections[a],feedback)
            out[a]["select"]=overhead.get(a,0.)
        return out
    return rows,after
