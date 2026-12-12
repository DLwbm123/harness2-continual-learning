from memory import (Job,Archive,Apply,ALPHABET,prompt,check,initial_scores,ARMS,HERE,support)
import json
import torch


@torch.no_grad()
def main():
    d=json.loads((HERE/"inputs.json").read_text())
    prefix=check(d)
    job=Job(HERE,ALPHABET)
    bank=Archive()
    rows=[]
    for t,block in enumerate(d["train"]):
        q=[prompt(prefix,r["text"]) for r in block]
        feats,y=job.forward(f"history{t}",q)
        x,v=initial_scores(feats,job.u)
        idx=bank.neighbors(x)
        if idx is not None:
            candidates={a:bank.score(idx,a) for a in ARMS[1:]}
            results={a:(v+s).argmax(1).tolist() for a,s in candidates.items() if a!="vote"}
            vote=candidates["vote"]
            results["vote"]=v.masked_fill(vote<vote.amax(1,keepdim=True),-torch.inf).argmax(1).tolist()
        else:
            results={a:y for a in ARMS[1:]}
        here=[dict(step=t,frozen=i,**{a:results[a][j] for a in ARMS[1:]}) for j,i in enumerate(y)]
        # This block is already decided before its own receipt becomes available.
        mask=support([r["receipt"] for r in block],d["tables"][t],x.device)
        best=bank.add(x,mask,v)
        for r,k in zip(here,best.tolist(),strict=True):
            r["accepted"]=k
        rows.extend(here)
        del feats
    job.cost["memory"]=bank.size()
    q=[prompt(prefix,text) for text in d["test"]]
    last=[dict(step=7) for _ in q]
    job.cost["rounding"]={}
    for a in ARMS:
        change=Apply(bank,a,job) if a!="frozen" else None
        feats,y=job.forward(a,q,change)
        for r,k in zip(last,y,strict=True):
            r[a]=k
        if change is not None:
            assert len(change.trace)==len(y)
            job.cost["rounding"][a]=sum(i!=j for i,j in zip(y,change.trace))
            if a=="evidence":
                for r,g in zip(last,sum(change.indices,[]),strict=True):
                    r["neighbours"]=g
        del feats
    job.end(rows+last)


if __name__=="__main__":
    main()
