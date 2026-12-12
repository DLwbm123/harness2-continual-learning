"""Fit from completed paired histories, never from the long deployment controls."""
import json
import time
import math
from plan82 import HERE,stage,MODES,HEADS,POINTS
from paths82 import Stream,Job,ALPHABET,prompt,brief,check,Bank,support,fit,code,reconstruct
from reduced import learn
import torch


def stamp():
    torch.cuda.synchronize()
    return time.monotonic()


def fit_models(bank,t,raw,maps,early,late):
    tick=stamp()
    h=torch.cat(early)
    final=torch.cat(late)
    y=code(reconstruct(bank,t)[0])
    read=fit(bank.x,y)
    mimic=code(torch.cat(raw))
    models={a:dict(early=fit(h,labels),direct=fit(final,labels))
            for a,labels in (("fixed",y),("raw",mimic))}
    base=stamp()
    arr=[torch.cat(block) for block in maps]
    predicted,whole=learn(h,arr)
    start=stamp()
    compact,last=learn(h[:,:2048]*math.sqrt(2.),arr)
    end=stamp()
    info=dict(step=t,stored=len(h),heads=base-tick,predict=start-base,position=end-start,
              whole=whole,last=last,
              paired_bytes=sum(b.element_size()*b.numel() for b in (*arr,h,final)),
              bank_bytes=bank.footprint())
    return read,models,predicted,compact,info


def evaluate(probe,t,short,long,read,models,predicted,compact,answers):
    for head in HEADS:
        for mode in MODES:
            w=models[head][mode] if mode in models[head] else (read if head=="fixed" else None)
            estimator=None
            if mode not in ("short","direct","long","early"):
                estimator=compact if mode=="position" else predicted
            val,_=probe.run(f"{t}_{head}_{mode}",mode,long if mode=="long" else short,w,estimator)
            for r,item in zip(answers,val,strict=True):
                r[head][mode].append(item)


@torch.no_grad()
def main():
    d=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(d)
    job=Job(HERE,ALPHABET)
    job.cost.update(rounding={},updates=[],archive=0.)
    probe=Stream(job)
    bank=Bank()
    raw,early,late=[],[],[]
    maps=[[] for _ in range(18)]
    answers=[{a:{m:[] for m in MODES} for a in HEADS} for _ in d["test"]]
    long=[prompt(prefix,s) for s in d["test"]]
    short=[brief(s) for s in d["test"]]
    for t,b in enumerate(d["train"]):
        teacher,(parts,x,v)=probe.run(f"teacher_{t}","teacher",[prompt(prefix,r["text"]) for r in b])
        _,(h,end)=probe.run(f"student_{t}","student",[brief(r["text"]) for r in b])
        start=stamp()
        for saved,src in zip(maps,parts,strict=True):
            saved.append(src)
        raw.append(torch.tensor(teacher,device=x.device))
        early.append(h)
        late.append(end)
        allowed=support([r["receipt"] for r in b],d["tables"][t],x.device)
        bank.add(x,allowed,v)
        job.cost["archive"]+=stamp()-start
        if t in POINTS:
            read,models,predicted,compact,info=fit_models(bank,t,raw,maps,early,late)
            job.cost["updates"].append(info)
            print("mapped",t,len(bank.x),info["whole"],round(stamp()-job.start,2),flush=True)
            evaluate(probe,t,short,long,read,models,predicted,compact,answers)
            del read,models,predicted,compact
        print("served",t,round(stamp()-job.start,2),flush=True)
    job.end(answers)


if __name__=="__main__":
    main()
