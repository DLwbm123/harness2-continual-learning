"""Synthetic labels only. No test split download or access here."""
from plan79 import ARMS,CORE,selection,stage,WORLDS
from holdout import split
from confirm import learn
from plan77 import measure,policy
from assess import score
import random
import torch
import torch.nn.functional as F


def verify_learning():
    torch.manual_seed(790)
    torch.set_num_threads(2)
    blocks=[]
    original=[]
    for t in range(2):
        n=80
        x=F.normalize(torch.randn(n,24))
        y=torch.arange(n)%77
        original.append(y)
        v=torch.randn(n,77)
        mask=(torch.arange(77)[None]//7==y[:,None]//7)
        blocks.append(dict(long=x,short=F.normalize(torch.randn(n,24)),scores=v,
                           sv=v.roll(3,1),mask=mask,fold=torch.arange(n)%4))
    a,w,q,report,edits=learn(blocks,original)
    assert edits==0 and torch.equal(w["anchor"],w["short"]) and all(t.shape==(24,77) for t in w.values())
    assert policy(report)["paired"]==q
    assert split([dict(text=t,label=0) for t in ("old","new","NEW!","")],{"old"},True)[0]==["new"]


def verify_score():
    cost=dict(evaluation={},training={},parts=[])
    logs=[]
    for world in WORLDS:
        bank=world=="bank"
        n,full,ntrain=(77,3080,9048) if bank else (150,5500,14972)
        rng=random.Random(641 if bank else 691)
        cost["evaluation"]["bank" if bank else "clinc"]=dict(n=n,total=full,rows=[[i,i] for i in range(n)],
                                                               dropped=dict(empty=full-n))
        items=[]
        for t in range(7):
            name=f"{world}_{t}"
            held=measure([[(True,False)]*80+[(False,True)]*920]) if t%2 else measure([[(True,True)]*1000])
            stats=dict(held=held,inside=held)
            q=policy(stats)["paired"]
            limits=selection(list(range(n)),q,rng)
            uses={}
            seen={}
            def part(a,k):
                cost["parts"].append(dict(name=name+"_"+a,n=k,seconds=.01,tokens=k))
            for a in CORE:
                part(a,n)
            for a,ids in limits.items():
                key=tuple(ids)
                if ids and key not in seen:
                    seen[key]=name+"_"+a
                    part(a,len(ids))
                uses[a]=seen.get(key)
            items.append(dict(q=q,details=stats,n=ntrain*(t+1)//7,uses=uses,changed=0))
            logs.extend([world,t,i,i,*([i]*len(ARMS))] for i in range(n))
        cost["training"][world]=items
    assert not any(score(logs,cost)["passed"].values())


if __name__=="__main__":
    verify_learning()
    verify_score()
    print("synthetic pairs, stable equivalence, deduplication and matched subsets checked")
