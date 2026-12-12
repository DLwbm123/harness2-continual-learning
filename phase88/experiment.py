"""Reproduce the closed feedback stream, then deliver responses with no within-stream writes."""
from plan88 import stage,HERE,ARMS,READS,SCENES,SEEDS
from switch88 import generate
from memory84 import Job,ALPHABET,prompt,check,frozen,Bank,support,fit_readout
from compile86 import Union,Compile
from transfer import initial_scores
import numpy as np
import torch
import time
import json


def now():
    torch.cuda.synchronize()
    return time.monotonic()


def rebuild(job,seed,batches,logs):
    old=torch.load(stage(84)/f"block0_{seed}.pt",map_location="cpu",weights_only=True)
    archive=Bank()
    active=Union()
    shared=None
    start=0
    for t,b in enumerate(batches):
        end=start+len(b["ids"])
        d={n:w[start:end].to(job.u.device) for n,w in old.items()}
        d["x"],d["v"]=initial_scores((d["main"],d["skip"]),job.u)
        start=end
        if active.rooms:
            active.view=Compile(active.rooms,d,shared)
            keys=active.view.obs["chosen"]
        else:
            keys=np.full(len(d["y"]),-1)
        mask=support(b["receipt"],b["table"],job.u.device)
        write,_=active.after(d,mask)
        archive.add(d["x"],mask,d["v"])
        shared=fit_readout(archive.x,archive.winner,len(ALPHABET))
        logs.extend([-1,seed,t,j,z,int(k),r] for j,z,k,r in
                    zip(b["ids"],d["y"].tolist(),keys,write.tolist(),strict=True))
    assert start==6300
    rooms=active.rooms
    return rooms,shared,dict(count=len(rooms),archive=archive.footprint()+sum(q.bank.footprint() for q in rooms))


def deploy(job,rooms,shared,d):
    v=Compile(rooms,d,shared)
    hist=torch.stack([r.h for r in rooms]).cpu().numpy()
    raw=d["y"].cpu().numpy()
    chosen,h=generate(raw,hist,v.obs["chosen"])
    labels=dict(frozen=d["y"])
    labels["shared"]=v.apply(job,np.zeros_like(raw))[0]
    labels["all"]=v.apply(job,np.full_like(raw,(1<<len(rooms))-1))[0]
    for tag in READS:
        labels[tag],head=v.apply(job,chosen[tag])
    labels["initial"]=v.apply(job,chosen["adaptive"],True)[0]
    meta=dict(solves=v.solves,used=len(set(chosen["adaptive"].tolist())),
              weights=len(v.weights),bytes=sum(w.numel()*w.element_size() for w in v.weights.values()))
    pred=torch.stack([labels[a] for a in ARMS],1).tolist()
    routes=np.stack([chosen[a] for a in READS],1).tolist()
    return pred,routes,h.tolist(),head,meta


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    menu=check(data)
    texts=[prompt(menu,r["text"]) for b in data["train"] for r in b]
    plans=json.loads((HERE/"inputs.json").read_text())
    job=Job(HERE,ALPHABET)
    job.cost.update(build=[],streams=[])
    logs=[]
    for seed,condition in zip(SEEDS,plans,strict=True):
        tic=now()
        rooms,shared,prior=rebuild(job,seed,condition["history"],logs)
        prior["seconds"]=now()-tic
        job.cost["build"].append(prior)
        for k,ids in enumerate(condition["orders"]):
            asks=[texts[j] for j in ids]
            d=frozen(job,f"input_{seed}_{k}",asks)
            tic=now()
            pred,route,h,head,meta=deploy(job,rooms,shared,d)
            meta.update(seconds=now()-tic)
            job.cost["streams"].append(meta)
            ref=[-1]*len(ids)
            if seed==SEEDS[0]:
                raw,ref=job.forward(f"check_{seed}_{k}",asks,head)
                assert head.i==len(ids)==len(ref)
                del raw
            logs.extend([k,seed,pos,j,*y,*r,v,check_id] for pos,(j,y,r,v,check_id) in
                        enumerate(zip(ids,pred,route,h,ref,strict=True)))
            print("order",seed,k,len(ids),round(now()-job.start,2),flush=True)
            del d,head
    job.end(logs)


if __name__=="__main__":
    main()
