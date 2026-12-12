from plan77 import HERE,WORLDS,ARMS,stage,groups,random
from regret import (assign,load,crossfit,Job,Direct,BANK,ALPHABET,bank_menu,
                    menu,brief,prompt,initial_scores)
import json
import time
import torch


def deploy(job,w,budget,name,qs,txt,rng):
    # Sort first. The full long reference is deliberately requested last.
    short,h=job.forward(name+"_short",[brief(s) for s in txt],Direct(job,w["short"]))
    x=initial_scores(short,job.u)[0]
    top=(x@w["short"]).topk(2,dim=1).values
    gap=(top[:,0]-top[:,1]).tolist()
    del short,x,top
    selection=groups(gap,budget,rng)
    uses={}
    result=dict(short=h)
    paid={}
    for a in ARMS[2:]:
        ids=tuple(selection[a])
        p=h.copy()
        if ids:
            if ids not in paid:
                tag=name+"_"+a
                fresh,y=job.forward(tag,[qs[i] for i in ids],Direct(job,w["long"]))
                del fresh
                paid[ids]=tag,y
            uses[a],answer=paid[ids]
            for i,r in zip(ids,answer,strict=True):
                p[i]=r
        else:
            uses[a]=None
        result[a]=p
    full,result["long"]=job.forward(name+"_long",qs,Direct(job,w["long"]))
    del full
    return [[v,*(result[a][i] for a in ARMS)] for i,v in enumerate(gap)],uses


@torch.no_grad()
def main():
    job=Job(HERE,ALPHABET)
    log=[]
    job.cost.update(batches={},learning=0.)
    for world in WORLDS:
        blocks=[]
        loc=[]
        rng=random.Random(770)
        bank=world=="bank"
        d=json.loads((stage(58 if bank else 69)/"inputs.json").read_text())
        prefix=(bank_menu if bank else menu)(d["terms"])
        assign(job,BANK if bank else ALPHABET)
        for t,b in enumerate(d["train"]):
            if t:
                tic=time.monotonic()
                w,budget,details=crossfit(blocks)
                torch.cuda.synchronize()
                seconds=time.monotonic()-tic
                job.cost["learning"]+=seconds
                print("assigned",world,t,budget,flush=True)
                txt=[r["text"] for r in b]
                qs=[prompt(prefix,s) for s in txt]
                r,uses=deploy(job,w,budget,f"{world}_{t}",qs,txt,rng)
                log.extend([world,t,i,*z] for i,z in enumerate(r))
                loc.append(dict(t=t,n=len(b),budget=budget,details=details,uses=uses,seconds=seconds))
            record,y=load(t,world,b,d["tables"][0 if world=="domain" else t],job.u.device)
            if not t:
                log.extend([world,0,i,None,*([v]*len(ARMS))] for i,v in enumerate(y))
            blocks.append(record)
        job.cost["batches"][world]=loc
    job.end(log)


if __name__=="__main__":
    main()
