"""Run each experiment in its own KV cache namespace. No reused features between systems."""
from schedule81 import (stage,HERE,SEEDS,FLOWS,ARMS,order,corpus,stream)
from online import (stamp,assign,ALPHABET,BANK,Policy,menu,bank_menu,prompt,brief,passage,rank)
from cached81 import Timed
import torch
import json


def texts(world):
    bank=world=="bank"
    d=json.loads((stage(58 if bank else 69)/"inputs.json").read_text())
    requests=[row["text"] for b in d["train"] for row in b]
    return (bank_menu if bank else menu)(d["terms"]),requests


def run(job,seed,arm,head,requests,signals):
    prefix,strategy=arm.split("_")
    ns=f"{seed}_{arm}"
    job.model.reset(ns,prefix=="reuse")
    policy=Policy(strategy)
    trace=[]
    responses=[]
    for t,ids in enumerate(stream(seed)):
        name=f"{ns}_{t}"
        start=stamp(job.u)
        n=len(ids)
        if strategy=="all":
            x=None
            selected=torch.arange(n,device=job.u.device)
            gaps=[None]*n
            short_cost=[[0,0]]*n
            initial=[None]*n
        else:
            a=passage(job,name+"_short",[brief(requests[i]) for i in ids],policy.short)
            initial=a["words"]
            x=a["x"]
            short_cost=job.model.detail
            if t:
                selected,gaps=rank(x,policy.short)
            else:
                selected,gaps=torch.arange(n,device=job.u.device),[None]*n
        use=selected.tolist()
        p=passage(job,name+"_long",[prompt(head,requests[ids[j]]) for j in use],policy.long)
        words=initial.copy()
        long_cost=[[0,0]]*n
        for j,ans,c in zip(use,p["words"],job.model.detail,strict=True):
            words[j]=ans
            long_cost[j]=c
        delivered=stamp(job.u)
        assert all(r is not None for r in words)
        stats=policy.learn(t,p,x,selected,signals[t])
        end=stamp(job.u)
        trace.append(dict(t=t,serve=delivered-start,total=end-start,**stats))
        responses.extend([o,y,g,*l,*s] for o,y,g,l,s in zip(words,initial,gaps,long_cost,short_cost,strict=True))
        print("measured",seed,arm,t,len(use),round(end-job.start,2),flush=True)
    job.cost["trials"].append(dict(seed=seed,mode=arm,updates=trace))
    return responses


@torch.no_grad()
def main():
    signals=json.loads((stage(80)/"inputs.json").read_text())
    job=Timed(HERE)
    records=[]
    for seed in FLOWS:
        world=corpus(seed)
        head,requests=texts(world)
        assign(job,BANK if world=="bank" else ALPHABET)
        out={arm:run(job,seed,arm,head,requests,signals[SEEDS.index(seed)]) for arm in order(seed)}
        idx=((t,i) for t,b in enumerate(stream(seed)) for i in b)
        records.extend([seed,t,i,*row] for (t,i),*row in zip(idx,*(out[a] for a in ARMS),strict=True))
    job.end(records)


if __name__=="__main__":
    main()
