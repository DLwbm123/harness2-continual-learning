"""Pair historical contexts before isolating the current catalog-free deployment path."""
from middle import (HERE,stage,Job,Intervention,Model,check,prompt,brief,ALPHABET,
                    Bank,support,reconstruct,code,fit,MODES,POINTS)
import json
import time
import torch


def evaluate(t,job,hook,chosen,readout,student,tests,short):
    actual,long=hook.run(job,f"ref{t}",tests)
    leader,_=hook.run(job,f"main{t}",tests,head=readout)
    solo,_=hook.run(job,f"brief{t}",short,head=student)
    outputs=[dict(frozen=b,long=a,short=s) for b,a,s in zip(actual,leader,solo,strict=True)]
    costs={}
    ref=long["h"]
    for name in MODES:
        for kind,weights in (("raw",None),("fixed",readout)):
            key=f"{kind}_{name}"
            y,measure=hook.run(job,f"{t}_{key}",short,mode=name,head=weights,target=ref,learner=chosen)
            costs[key]=measure
            for r,z in zip(outputs,y,strict=True):
                r[key]=z
    return outputs,costs


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    hook=Intervention(job)
    bank=Bank()
    model=Model(job.u.device)
    long=[prompt(prefix,s) for s in data["test"]]
    short=[brief(s) for s in data["test"]]
    train=[]
    end=[dict(step=7,attempts=[]) for _ in long]
    saved={k:[] for k in ("x","ids","z","source_ids","d","end")}
    job.cost.update(updates=[],learner=0.)
    for t,block in enumerate(data["train"]):
        primary,source=hook.run(job,f"full{t}",[prompt(prefix,r["text"]) for r in block])
        base,served=hook.run(job,f"small{t}",[brief(r["text"]) for r in block])
        train.extend(dict(step=t,frozen=y,raw=b) for y,b in zip(primary,base,strict=True))
        started=time.monotonic()
        for k in ("x","ids","z","end"):
            saved[k].append(served[k])
        saved["source_ids"].append(source["ids"])
        saved["d"].append(source["h"]-served["h"])
        mask=support([r["receipt"] for r in block],data["tables"][t],job.u.device)
        bank.add(source["end"],mask,source["v"])
        del source,served
        if t in POINTS:
            y=reconstruct(bank,t)[0]
            readout=fit(bank.x,code(y))
            student=fit(torch.cat(saved["end"]),code(y))
            update=model.learn(**{k:torch.cat(v) for k,v in saved.items() if k!="end"})
            torch.cuda.synchronize()
            job.cost["learner"]+=time.monotonic()-started
            update["gains"]={str(e):v for e,v in update["gains"].items()}
            update["step"]=t
            print("select",t,update["ids"],flush=True)
            out,profile=evaluate(t,job,hook,model,readout,student,long,short)
            update["profile"]=profile
            job.cost["updates"].append(update)
            for r,item in zip(end,out,strict=True):
                r["attempts"].append(item)
        else:
            torch.cuda.synchronize()
            job.cost["learner"]+=time.monotonic()-started
    job.cost["history_bytes"]=sum(x.numel()*x.element_size() for g in saved.values() for x in g)
    job.cost["extra_weights"]=hook.w.numel()*hook.w.element_size()
    job.end(train+end)


if __name__=="__main__":
    main()
