import json
import time
import random
import torch
from transfer import (Job,ALPHABET,HERE,stage,prompt,brief,initial_scores,
                      check,cached_block,support,Dual,BASE,store)


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    learner=Dual()
    train=[]
    rng=random.Random(641)
    n=len(data["test"])
    end=[dict(step=7,attempts=[]) for _ in range(n)]
    long=[prompt(prefix,s) for s in data["test"]]
    short=[brief(s) for s in data["test"]]
    job.cost.update(updates=[],cache=0,learner=0.,rounding=[])
    for t,block in enumerate(data["train"]):
        feats,y=job.forward(f"history{t}",[brief(r["text"]) for r in block])
        begin=time.monotonic()
        x,v=initial_scores(feats,job.u)
        del feats
        job.cost["cache"]+=store(HERE,t,x,v,y)
        lf=cached_block(stage(60),t,job.u.device)
        assert len(lf["x"])==len(x)==len(block)
        pred=learner.before(lf,x)
        train.extend(dict(step=t,**{a:pred[a][j] for a in BASE}) for j in range(len(x)))
        mask=support([r["receipt"] for r in block],data["tables"][t],x.device)
        target,own=learner.after(t,lf,x,v,mask)
        torch.cuda.synchronize()
        job.cost["learner"]+=time.monotonic()-begin
        job.cost["updates"].append(dict(n=len(target),different=int((target!=own).sum())))
        attempts=[{} for _ in range(n)]
        errors={}
        for a in BASE:
            q=long if a in ("frozen","vote","long") else short
            edit=learner.offset(a,job)
            feats,y=job.forward(f"{t}_{a}",q,edit)
            if hasattr(edit,"pred"):
                errors[a]=sum(i!=j for i,j in zip(y,edit.pred,strict=True))
            if a=="short":
                x_test=initial_scores(feats,job.u)[0]
                top=(x_test@learner.w["short"]).topk(2,dim=1).values
                gaps=(top[:,0]-top[:,1]).tolist()
            for r,g in zip(attempts,y,strict=True):
                r[a]=g
            del feats
        job.cost["rounding"].append(errors)
        for r,g in zip(attempts,gaps,strict=True):
            r["gap"]=g
        ids=sorted(range(n),key=lambda j:gaps[j])[:n//5]
        for a,selection in (("restore",ids),("random",rng.sample(range(n),n//5))):
            keep=set(selection)
            for j,r in enumerate(attempts):
                r[a]=r["short"]
                r[a+"_chosen"]=j in keep
            ordered=sorted(selection)
            feats,y=job.forward(f"{t}_{a}",[long[j] for j in ordered],learner.offset("long",job))
            for j,g in zip(ordered,y,strict=True):
                attempts[j][a]=g
            del feats
        for r,g in zip(end,attempts,strict=True):
            r["attempts"].append(g)
    for r,i,j in zip(train,target.tolist(),own.tolist(),strict=True):
        r.update(teacher_label=i,own_label=j)
    job.cost.update(sizes=learner.sizes())
    job.end(train+end)


if __name__=="__main__":
    main()
