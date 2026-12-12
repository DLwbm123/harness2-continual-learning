from design import HERE,CASES,stage
from packing import (source,Job,School,ALPHABET,frozen,compare,recover,actual,support)
from revision import check
import torch
import json
import time


@torch.no_grad()
def main():
    streams=json.loads((HERE/"inputs.json").read_text())
    previous=json.loads((stage(58)/"inputs.json").read_text())
    menu=check(previous)
    job=Job(HERE,ALPHABET)
    qs,base,audit=source(job,menu,previous["train"])
    print("reconstructed default batch mismatches",sum(z["choices"] for z in audit),flush=True)
    job.cost.update(original=audit,paired=[],math_seconds=0.)
    decisions=[]
    for (seed,_),blocks in zip(CASES,streams,strict=True):
        states=[School(job) for _ in range(2)]
        measured=[]
        for t,item in enumerate(blocks):
            assert set(item)=={"table","receipt","ids"}
            ids=item["ids"]
            queries=[qs[i] for i in ids]
            a={k:v[ids] for k,v in base.items()}
            b=frozen(job,f"frozen_{seed}_{t}",queries)
            measured.append(compare(a,b))
            native=actual(job,states[1],queries,b["y"],t) if seed!=650 else None
            tic=time.monotonic()
            paired=[u for state,record in zip(states,[a,b],strict=True) for u in recover(job,state,record)]
            if native is not None:
                paired.append(native)
            for i,z in zip(ids,torch.stack(paired,1).tolist(),strict=True):
                decisions.append([seed,t,i,*z])
            mask=support(item["receipt"],item["table"],job.u.device)
            for state,record in zip(states,[a,b],strict=True):
                state.after(record["x"],record["v"],mask)
            torch.cuda.synchronize()
            job.cost["math_seconds"]+=time.monotonic()-tic
            print("aligned",seed,t,len(queries),flush=True)
        job.cost["paired"].append(measured)
    job.end(decisions)


if __name__=="__main__":
    main()
