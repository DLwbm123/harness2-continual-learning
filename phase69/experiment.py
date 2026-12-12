"""One frozen representation stream and two completely separate receipt histories."""
from multiview import (HERE,Job,ALPHABET,WORLDS,BASE,brief,prompt,verify,TwoViews,support,
                       initial_scores)
import json
import time
import torch
import random


def history(job,t,role,qs):
    feats,y=job.forward(f"h{t}_{role}",qs)
    x,v=initial_scores(feats,job.u)
    assert x.shape==(len(qs),2048) and v.shape==(len(qs),150)
    path=HERE/f"record{t}_{role}.pt"
    assert not path.exists()
    torch.save(dict(x=x.cpu(),v=v.cpu(),y=torch.tensor(y)),path)
    job.cost["cache"]+=path.stat().st_size
    return dict(x=x,v=v,y=y)


def evaluate(job,name,learner,long,short,baseline):
    n=len(long)
    attempts=[{} for _ in range(n)]
    errors={}
    for a in BASE:
        q=long if a in ("frozen","vote","long") else short
        edit=learner.offset(a,job)
        feats,y=job.forward(f"{name}_{a}",q,edit)
        if hasattr(edit,"pred"):
            errors[a]=sum(i!=j for i,j in zip(y,edit.pred,strict=True))
        if a=="short":
            x=initial_scores(feats,job.u)[0]
            top=(x@learner.w[a]).topk(2,dim=1).values
            gaps=(top[:,0]-top[:,1]).tolist()
        for r,b in zip(attempts,y,strict=True):
            r[a]=b
        del feats
    for r,d in zip(attempts,gaps,strict=True):
        r["gap"]=d
    selected=sorted(range(n),key=lambda j:gaps[j])[:n//5]
    for a,choice in (("restore",selected),("random",baseline)):
        included=set(choice)
        for j,r in enumerate(attempts):
            r[a]=r["short"]
            r[a+"_chosen"]=j in included
        ordered=sorted(included)
        feats,y=job.forward(f"{name}_{a}",[long[i] for i in ordered],learner.offset("long",job))
        for j,b in zip(ordered,y,strict=True):
            attempts[j][a]=b
        del feats
    return attempts,errors


@torch.no_grad()
def main():
    data=json.loads((HERE/"inputs.json").read_text())
    prefix=verify(data)
    job=Job(HERE,ALPHABET)
    learners={a:TwoViews() for a in WORLDS}
    job.cost.update(history_lengths=[],dev=len(data["test"]),cache=0,learner=0.,updates=[],rounding=[])
    rng=random.Random(691)
    long=[prompt(prefix,s) for s in data["test"]]
    short=[brief(s) for s in data["test"]]
    train=[]
    end=[dict(step=7,domain=[],moving=[]) for _ in short]
    last={}
    for t,block in enumerate(data["train"]):
        job.cost["history_lengths"].append(len(block))
        lf=history(job,t,"long",[prompt(prefix,r["text"]) for r in block])
        sf=history(job,t,"short",[brief(r["text"]) for r in block])
        tic=time.monotonic()
        pred={a:v.before(lf,sf) for a,v in learners.items()}
        train.extend(dict(step=t,**{a:{k:p[k][j] for k in BASE} for a,p in pred.items()}) for j in range(len(block)))
        updates={}
        for name,v in learners.items():
            table=data["tables"][0 if name=="domain" else t]
            mask=support([r[name] for r in block],table,job.u.device)
            teacher,own=v.after(t,lf,sf,mask)
            last[name]=teacher,own
            updates[name]=dict(n=len(teacher),different=int((teacher!=own).sum()))
        torch.cuda.synchronize()
        job.cost["learner"]+=time.monotonic()-tic
        job.cost["updates"].append(updates)
        del lf,sf
        baseline=rng.sample(range(len(end)),len(end)//5)
        errors={}
        for name,learner in learners.items():
            attempts,errors[name]=evaluate(job,f"{name}{t}",learner,long,short,baseline)
            for r,a in zip(end,attempts,strict=True):
                r[name].append(a)
        job.cost["rounding"].append(errors)
    for name,(teacher,own) in last.items():
        for r,i,j in zip(train,teacher.tolist(),own.tolist(),strict=True):
            r[name].update(teacher_label=i,own_label=j)
    job.cost["params"]=learners["domain"].w["long"].numel()
    job.cost["training_store"]=learners["domain"].teacher.footprint()
    job.end(train+end)


if __name__=="__main__":
    main()
