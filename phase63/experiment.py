"""Dev questions are read-only and never supplied with outcome labels."""
from partition import HERE,stage,Job,ALPHABET,check,prompt,Stream,cached_block,ARMS
import time
import json
import torch


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    prefix=check(data)
    job=Job(HERE,ALPHABET)
    stream=Stream(job.u.size(1),len(ALPHABET),job.u.device)
    job.cost.update(updates=[],learner=0.,rounding=[])
    train=[]
    qs=[prompt(prefix,text) for text in data["test"]]
    end=[dict(step=7,attempts=[]) for _ in qs]
    for t,block in enumerate(data["train"]):
        begin=time.monotonic()
        features=cached_block(stage(60),t,job.u.device)
        x,v=features["x"],features["v"]
        assert len(block)==len(x)
        pred=stream.before(x,v,features["y"].tolist())
        train.extend(dict(step=t,**{a:pred[a][j] for a in ARMS}) for j in range(len(block)))
        update=stream.after(x,v,[r["receipt"] for r in block],data["tables"][t])
        torch.cuda.synchronize()
        job.cost["learner"]+=time.monotonic()-begin
        job.cost["updates"].append(update)
        print("updated",t,update,flush=True)
        del features
        attempts=[{} for _ in qs]
        discrepancies={}
        for a in ARMS:
            edit=stream.offset(a,job)
            feats,y=job.forward(f"{t}_{a}",qs,edit)
            for row,choice in zip(attempts,y,strict=True):
                row[a]=choice
            if hasattr(edit,"pred"):
                discrepancies[a]=sum(i!=j for i,j in zip(y,edit.pred,strict=True))
            del feats
        job.cost["rounding"].append(discrepancies)
        for row,g in zip(end,attempts,strict=True):
            row["attempts"].append(g)
    job.end(train+end)


if __name__=="__main__":
    main()
