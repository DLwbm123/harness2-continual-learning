"""A new stream is processed from scratch. No replay of previous stream representations."""
import torch
import time
import json
from exposure import (ARMS,ROUTES,Job,School,ALPHABET,prompt,initial_scores,check,support,HERE)


def execute(job,school,qs,name):
    outputs=[{} for _ in qs]
    raw=None
    for a in ARMS:
        if not len(school.r) and a!="frozen":
            for r in outputs:
                r[a]=r["frozen"]
                if a in ROUTES:
                    r[a+"_use"]=False
            continue
        edit=school.offset(a,job)
        feats,y=job.forward(f"{name}_{a}",qs,edit)
        if a=="frozen":
            raw=initial_scores(feats,job.u)
        for r,z in zip(outputs,y,strict=True):
            r[a]=z
        if a in ROUTES:
            for r,z in zip(outputs,edit.take,strict=True):
                r[a+"_use"]=z
        del feats
    return outputs,raw


@torch.no_grad()
def main():
    data=json.loads((HERE/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    school=School(job)
    qs=[prompt(prefix,x) for x in data["test"]]
    all_rows=[]
    end=[dict(step=14,attempts=[]) for _ in qs]
    job.cost.update(updates=[],learner=0.)
    for t,block in enumerate(data["train"]):
        local=[prompt(prefix,r["text"]) for r in block]
        pred,(x,v)=execute(job,school,local,f"history{t}")
        all_rows.extend(dict(step=t,changes=[],**r) for r in pred)
        started=time.monotonic()
        mask=support([r["receipt"] for r in block],data["tables"][t],x.device)
        cost,targets,hits=school.after(x,v,mask)
        changes=torch.stack([targets[k] for k in ("anchor","full","mutual")]+[hits],1).tolist()
        for r,b in zip(all_rows,changes,strict=True):
            r["changes"].append(b)
        torch.cuda.synchronize()
        job.cost["learner"]+=time.monotonic()-started
        job.cost["updates"].append(cost)
        print("updated",t,len(all_rows),cost["mutual"],flush=True)
        dev,_=execute(job,school,qs,f"dev{t}")
        for r,p in zip(end,dev,strict=True):
            r["attempts"].append(p)
    job.cost.update(archive=school.bank.footprint(),radius_bytes=school.r.numel()*school.r.element_size(),
                    params=school.fit["mutual"].w.numel(),solve=school.fit["mutual"].size(),
                    check={a:v.audit(school.bank) for a,v in school.fit.items()})
    job.end(all_rows+end)


if __name__=="__main__":
    main()
