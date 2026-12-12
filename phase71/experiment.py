"""Actual Y/N calls, no gold states. Final calls and follow-up questions observed after delivery."""
from intervals import Job,Binary,Learner,initial_scores
from layout import HERE,DEPLOY,CHECKS,queries
import torch
import time
import json


def decisions(spans,pred):
    results=[]
    for left,right,n in spans:
        turns=[]
        for i in range(left,right,n):
            # A one bit means that the user has just supplied this field.
            turns.append([sum((int(x==0)<<j) for j,x in enumerate(pred[a][i:i+n])) for a in DEPLOY])
        results.append(turns)
    return results


def history(job,learner,cases,specs,t):
    ls,spans=queries(cases,specs,True)
    ss,check=queries(cases,specs,False)
    assert spans==check and all(set(c)=={"spec","turns"} for c in cases)
    hf,long=job.forward(f"{t}_hist_long",ls)
    vl=initial_scores(hf,job.u)[1]
    del hf
    h,short=job.forward(f"{t}_hist_short",ss)
    x,vs=initial_scores(h,job.u)
    del h
    before=learner.predict(x,long,short)
    return decisions(spans,before),x,vl[:,0]-vl[:,1],vs[:,0]-vs[:,1],spans


@torch.no_grad()
def main():
    d=json.loads((HERE/"inputs.json").read_text())
    assert set(d)=={"specs","dev","batches"} and all(set(c)=={"spec","turns"} for c in d["dev"])
    specs=d["specs"]
    job=Job(HERE,"YN")
    school=Learner(job)
    assert len(d["batches"])==7
    dl,dev=queries(d["dev"],specs,True)
    ds,other=queries(d["dev"],specs,False)
    assert dev==other
    rows=[]
    end=[dict(step=7,answers=[]) for c in d["dev"]]
    job.cost.update(learned=school.fit["interval"].w.numel(),state=school.fit["interval"].size(),
                    updates=[],learner=0.,rounding=[])
    for t,b in enumerate(d["batches"]):
        assert set(b)=={"cases","receipts"}
        result,x,vl,vs,spans=history(job,school,b["cases"],specs,t)
        rows.extend(dict(step=t,answers=[q]) for q in result)
        tic=time.monotonic()
        info=school.after(x,vl,vs,spans,b["receipts"])
        del x,vl,vs
        torch.cuda.synchronize()
        job.cost["learner"]+=time.monotonic()-tic
        job.cost["updates"].append(info)
        print("observed",t,info["keys"],info["skipped"],flush=True)
        if t in CHECKS:
            preds={}
            rounding={}
            for a in DEPLOY:
                update=Binary(job,school.fit[a].w) if a in school.fit else None
                h,answers=job.forward(f"{t}_dev_{a}",dl if a=="long" else ds,update)
                preds[a]=answers
                if update is not None:
                    rounding[a]=sum(int(i!=j) for i,j in zip(answers,update.top,strict=True))
                del h
            job.cost["rounding"].append(rounding)
            for r,v in zip(end,decisions(dev,preds),strict=True):
                r["answers"].append(v)
    job.end(rows+end)


if __name__=="__main__":
    main()
