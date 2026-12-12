"""Matched alternatives on the same history. No held-out request enters the fitting routine."""
from plan79 import HERE,stage,CORE,ARMS,selection
from regret import Bank,fit,code,reconstruct,Direct,crossfit,initial_scores,brief,prompt
from revision import Apply
from multiview import Vote
import torch


def learn(blocks,original):
    short=Bank()
    long=Bank()
    for b in blocks:
        short.add(b["short"],b["mask"],b["sv"])
        long.add(b["long"],b["mask"],b["scores"])
    w,q,info=crossfit(blocks)
    t=len(blocks)-1
    own=reconstruct(short,t)[0]
    labels=reconstruct(long,t)[0]
    k=short.mask.shape[1]
    size=short.mask.sum(1,keepdim=True)
    p=torch.where(short.mask,.9/size,.1/(k-size)).log()
    w["uniform"]=fit(short.x,p-p.mean(1,keepdim=True))
    w["own"]=fit(short.x,code(own,k))
    w["mimic"]=fit(short.x,code(torch.cat(original),k))
    w["anchor"]=fit(short.x,code(long.winner,k))
    changes=int((labels!=long.winner).sum())
    return long,w,q["paired"],info,changes


def deploy(job,name,bank,model,w,query,guided,short,rng):
    y={}
    x,y["short"]=job.forward(name+"_short",short,Direct(job,w["short"]))
    hidden=initial_scores(x,job.u)[0]
    top=(hidden@w["short"]).topk(2,dim=1).values
    gap=(top[:,0]-top[:,1]).tolist()
    del x,hidden
    selected=selection(gap,query,rng)
    by_list={}
    uses={}
    for arm,ids in selected.items():
        key=tuple(ids)
        result=y["short"].copy()
        if ids:
            if key not in by_list:
                tag=name+"_"+arm
                x,ans=job.forward(tag,[guided[j] for j in ids],Direct(job,w["long"]))
                del x
                by_list[key]=tag,ans
            uses[arm],fresh=by_list[key]
            for i,r in zip(ids,fresh,strict=True):
                result[i]=r
        else:
            uses[arm]=None
        y[arm]=result
    for a in CORE[:-1]:
        if a=="frozen":
            model_edit=None
        elif a=="vote":
            model_edit=Apply(model,"vote",job) if bank else Vote(model,job)
        else:
            model_edit=Direct(job,w[a])
        x,y[a]=job.forward(name+"_"+a,guided if a in ("frozen","vote","long") else short,model_edit)
        del x
    return [[v,*(y[a][i] for a in ARMS)] for i,v in enumerate(gap)],uses
