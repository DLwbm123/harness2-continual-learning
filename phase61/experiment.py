"""Feedback is disclosed only after each block's prequential outputs are fixed."""
from updates import (HERE,stage,cached_block,Apply,Change,Job,ALPHABET,prompt,check,support,
                     Bank,Patches,PARAM,ARMS,PATCH)
import json
import torch
import time


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    bank=Bank()
    solver=Patches(job.u.shape[1],len(ALPHABET),job.u.device)
    job.cost.update(updates=[],history_bytes=0)
    train=[]
    start=time.monotonic()
    for t,block in enumerate(data["train"]):
        print("replay",t,len(block),flush=True)
        feat=cached_block(stage(60),t,job.u.device)
        x,v=feat["x"],feat["v"]
        assert len(x)==len(block)
        job.cost["history_bytes"]+=sum(a.numel()*a.element_size() for a in (x,v,feat["y"]))
        pred={a:feat["y"].tolist() for a in ARMS}
        if t:
            pred["vote"]=bank.infer(x,v)[0].tolist()
            for a,w in solver.params.items():
                pred[a]=(v+x@w).argmax(1).tolist()
        train.extend(dict(step=t,revisions=[],**{a:pred[a][j] for a in ARMS}) for j in range(len(x)))
        mask=support([r["receipt"] for r in block],data["tables"][t],x.device)
        bank.add(x,mask,v)
        job.cost["updates"].append(solver.advance(bank,t,x,v))
        edits=torch.stack([solver.installed[a] for a in PATCH],dim=1)
        for r,g in zip(train,edits.tolist(),strict=True):
            r["revisions"].append(g)
        del feat
    for r,i in zip(train,solver.prior.tolist(),strict=True):
        r["early"]=i
    err=solver.check(bank)
    torch.cuda.synchronize()
    job.cost.update(learning=time.monotonic()-start,check=err,fast=bank.size(),archive=bank.footprint(),
                    stats=solver.footprint(),params=solver.w.numel())
    qs=[prompt(prefix,text) for text in data["test"]]
    end=[dict(step=7) for _ in qs]
    for a in ARMS:
        edit=None
        if a=="vote":
            edit=Apply(bank,a,job)
        elif a in PARAM:
            edit=Change(solver.params[a],job.b)
        feats,y=job.forward(a,qs,edit)
        for r,i in zip(end,y,strict=True):
            r[a]=i
        del feats
    job.end(train+end)


if __name__=="__main__":
    main()
