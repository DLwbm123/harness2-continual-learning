"""Only version-level receipts are available here. Fine labels stay on the scoring machine."""
from slow import (Bank,Apply,Job,Change,Hybrid,support,ALPHABET,check,prompt,initial_scores,
                  Moments,PARAM,ARMS,HERE,stage,residual)
import json
import torch


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    bank=Bank()
    results=[]
    solver={a:Moments(job.u.size(1),77,job.u.device) for a in PARAM}
    job.cost["updates"]=[]
    for t,block in enumerate(data["train"]):
        feats,y=job.forward(f"history{t}",[prompt(prefix,r["text"]) for r in block])
        x,v=initial_scores(feats,job.u)
        del feats
        pred={a:y for a in ARMS}
        if t:
            vote,ok=bank.infer(x,v)
            pred["vote"]=vote.tolist()
            for a in PARAM:
                if a!="delayed" or (bank.written>=0).any():
                    pred[a]=(v+x@solver[a].w).argmax(1).tolist()
            pred["joint"]=torch.where(ok,vote,torch.tensor(pred["delayed"],device=x.device)).tolist()
        rows=[dict(step=t,**{a:pred[a][j] for a in ARMS}) for j in range(len(block))]
        # No access to feedback for the current block before this point.
        mask=support([r["receipt"] for r in block],data["tables"][t],x.device)
        hard=bank.add(x,mask,v)
        current=torch.arange(len(results),len(results)+len(block),device=x.device)
        now=bank.revisit(current)[0] if t else hard
        new=bank.wait(t)
        for a,choice in (("uniform",mask),("hard",hard),("immediate",now)):
            solver[a].add(x,residual(v,choice))
            solver[a].fit()
        if len(new):
            solver["delayed"].add(bank.x[new],residual(bank.v[new],bank.target[new]))
            solver["delayed"].fit()
        for r,b,c in zip(rows,hard.tolist(),now.tolist(),strict=True):
            r.update(accepted=b,early=c)
        results.extend(rows)
        job.cost["updates"].append(dict(added=len(new),total=int((bank.written>=0).sum()),
              norms={a:float(s.w.norm()) for a,s in solver.items()}))
    for r,y,t in zip(results,bank.target.tolist(),bank.written.tolist(),strict=True):
        r.update(late=y,written=t)
    job.cost.update(fast=bank.size(),archive=bank.footprint(),stats=solver["delayed"].size(),
                    params=solver["delayed"].w.numel())
    qs=[prompt(prefix,text) for text in data["test"]]
    end=[dict(step=7) for _ in qs]
    assert (bank.written>=0).any()
    for a in ARMS:
        edit=None
        if a=="vote":
            edit=Apply(bank,"vote",job)
        elif a=="joint":
            edit=Hybrid(bank,solver["delayed"].w,job)
        elif a in PARAM:
            edit=Change(solver[a].w,job.b)
        feats,y=job.forward(a,qs,edit)
        for r,i in zip(end,y,strict=True):
            r[a]=i
        if a=="joint":
            for r,used in zip(end,edit.used,strict=True):
                r["external"]=used
        del feats
    job.end(results+end)


if __name__=="__main__":
    main()
