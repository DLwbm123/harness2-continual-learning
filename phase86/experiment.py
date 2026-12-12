"""Re-read the training pass at its original positions. Retain all old predictions as controls."""
from plan86 import HERE,stage,SEEDS,SCENES
from compile86 import Union
from memory84 import Job,Stream,ALPHABET,support,check,prompt
from transfer import initial_scores
import time
import torch
import json


def now():
    torch.cuda.synchronize()
    return time.monotonic()


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    menu=check(data)
    texts=[prompt(menu,r["text"]) for b in data["train"] for r in b]
    streams=json.loads((stage(84)/"inputs.json").read_text())
    assert len(streams)==len(SCENES)
    job=Job(HERE,ALPHABET)
    job.cost.update(old=0.,read=0.,update=0.,streams=[])
    rows=[]
    for k,plans in enumerate(streams):
        for seed,plan in zip(SEEDS,plans,strict=True):
            data=torch.load(stage(84)/f"block{k}_{seed}.pt",map_location="cpu",weights_only=True)
            assert set(data)=={"main","skip","y"} and all(len(q)==len(texts) for q in data.values())
            trace=[]
            old=Stream()
            method=Union()
            start=0
            for t,b in enumerate(plan):
                idx=b["ids"]
                end=start+len(idx)
                d={name:v[start:end].to(job.u.device) for name,v in data.items()}
                d["x"],d["v"]=initial_scores((d["main"],d["skip"]),job.u)
                start=end
                tic=now()
                previous,_,_=old.before(job,d)
                job.cost["old"]+=now()-tic
                tic=now()
                results,flags,head=method.before(job,d,getattr(old,"fixed",None),old.programs["mixture"].rooms)
                job.cost["read"]+=now()-tic
                ref=[-1]*len(idx)
                if seed==SEEDS[0]:
                    if not t:
                        ref=d["y"].tolist()
                    else:
                        raw,ref=job.forward(f"check_{k}_{t}",[texts[j] for j in idx],head)
                        assert head.i==len(ref)==len(idx)
                        del raw
                mask=support(b["receipt"],b["table"],job.u.device)
                tic=now()
                write,stats=method.after(d,mask)
                job.cost["update"]+=now()-tic
                tic=now()
                old.after(d,mask)
                job.cost["old"]+=now()-tic
                trace.append(stats)
                answers=torch.cat([previous,results,flags,write[:,None]],1).tolist()
                rows.extend([k,seed,t,i,*r,h] for i,r,h in zip(idx,answers,ref,strict=True))
            assert start==len(texts)
            job.cost["streams"].append(trace)
            print("stream",k,seed,start,round(now()-job.start,2),flush=True)
            del old,method,data,head
    job.end(rows)


if __name__=="__main__":
    main()
