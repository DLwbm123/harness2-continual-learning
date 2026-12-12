"""Run model prefixes at their actual arrival positions. No development set labels or task IDs."""
from decoder import (check,HERE,stage,prompt,Job,ALPHABET,Loop,support,choose,frozen)
from spec76 import ARMS,SEEDS,WORLDS
import torch
import json
import time


@torch.no_grad()
def main():
    inputs=json.loads((HERE/"inputs.json").read_text())
    d=json.loads((stage(58)/"inputs.json").read_text())
    menu=check(d)
    queries=[prompt(menu,r["text"]) for b in d["train"] for r in b]
    job=Job(HERE,ALPHABET)
    assert len(queries)==9048 and len(inputs)==len(WORLDS)
    job.cost.update(updates=[],different=[],readout_seconds=0.,fit_seconds=0.)
    logs=[]
    for k,group in enumerate(inputs):
        for seed,stream in zip(SEEDS,group,strict=True):
            state=Loop()
            progress=[]
            changed=[0]*len(ARMS)
            seen=set()
            for t,b in enumerate(stream):
                assert set(b)=={"ids","table","receipt"}
                ids=b["ids"]
                assert not seen.intersection(ids) and len(ids)==len(set(ids))
                seen.update(ids)
                q=[queries[i] for i in ids]
                a=frozen(job,f"input_{k}_{seed}_{t}",q)
                tic=time.monotonic()
                before,checkhead,delta=choose(job,state,a)
                changed=[i+j for i,j in zip(changed,delta.tolist(),strict=True)]
                torch.cuda.synchronize()
                job.cost["readout_seconds"]+=time.monotonic()-tic
                ref=[-1]*len(ids)
                if seed==SEEDS[0]:
                    if t:
                        feats,ref=job.forward(f"confirm_{k}_{t}",q,checkhead)
                        assert checkhead.i==len(ids)
                        del feats
                    else:
                        ref=a["y"].tolist()
                logs.extend([k,seed,t,i,*z,v] for i,z,v in zip(ids,before.tolist(),ref,strict=True))
                tic=time.monotonic()
                mask=support(b["receipt"],b["table"],a["x"].device)
                progress.append(state.after(a["x"],a["v"],a["y"],mask))
                torch.cuda.synchronize()
                job.cost["fit_seconds"]+=time.monotonic()-tic
                del a,checkhead
            assert len(seen)==9048 and len(progress)==21
            job.cost["updates"].append(progress)
            job.cost["different"].append(changed)
            print("stream",k,seed,len(seen),round(time.monotonic()-job.start,1),flush=True)
            del state
    job.end(logs)


if __name__=="__main__":
    main()
