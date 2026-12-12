from revision import (HERE,stage,Job,ALPHABET,prompt,check,Apply,Change,Direct,Bank,State,
                      initial_scores,support,cache_block,PARAM,ARMS,reconstruct)
import json
import torch


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    bank=Bank()
    solver={a:State(job.u.shape[1],len(ALPHABET),job.u.device) for a in PARAM}
    job.cost.update(updates=[],cache=0)
    train=[]
    for t,block in enumerate(data["train"]):
        feats,out=job.forward(f"history{t}",[prompt(prefix,r["text"]) for r in block])
        x,v=initial_scores(feats,job.u)
        job.cost["cache"]+=cache_block(HERE,t,x,v,out,feats)
        del feats
        pred={a:out for a in ARMS}
        if t:
            pred["vote"]=bank.infer(x,v)[0].tolist()
            for a,s in solver.items():
                if s.active:
                    z=x@s.w
                    pred[a]=(z+v if a=="residual" else z).argmax(1).tolist()
        train.extend(dict(step=t,edits=[],**{a:pred[a][j] for a in ARMS}) for j in range(len(x)))
        # No label or receipt has been used for this block up to this line.
        mask=support([r["receipt"] for r in block],data["tables"][t],x.device)
        bank.add(x,mask,v)
        winners,ok=reconstruct(bank,t)
        revise=winners.masked_fill(~ok,-1)
        once=(bank.target<0)&ok
        bank.target[once]=winners[once]
        current=torch.cat([solver["current"].old,winners[-len(x):]])
        actions=dict(fixed=bank.target,current=current,residual=bank.target,revise=revise,full=winners)
        job.cost["updates"].append({a:solver[a].apply(bank,y,a) for a,y in actions.items()})
        for r,z in zip(train,revise.tolist(),strict=True):
            r["edits"].append(z)
    for r,now,full in zip(train,current.tolist(),winners.tolist(),strict=True):
        r.update(early=now,latest=full)
    job.cost["check"]={a:solver[a].audit(bank) for a in ("revise","full")}
    job.cost.update(fast=bank.size(),archive=bank.footprint(),
                    stats=solver["revise"].size()+solver["revise"].old.numel()*8,
                    params=solver["revise"].w.numel(),rounding={})
    qs=[prompt(prefix,text) for text in data["test"]]
    end=[dict(step=7) for _ in qs]
    for a in ARMS:
        edit=None
        if a=="vote":
            edit=Apply(bank,a,job)
        elif a=="residual":
            edit=Change(solver[a].w,job.b)
        elif a in PARAM:
            edit=Direct(job,solver[a].w)
        feats,y=job.forward(a,qs,edit)
        if isinstance(edit,Direct):
            job.cost["rounding"][a]=sum(i!=j for i,j in zip(y,edit.pred,strict=True))
        for r,i in zip(end,y,strict=True):
            r[a]=i
        del feats
    job.end(train+end)


if __name__=="__main__":
    main()
