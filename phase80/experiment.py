"""New native arrivals. Store numeric decisions before releasing each batch of delayed receipts."""
from setup80 import SEEDS,HERE,ARMS,corpus,stage,stream
from online import Job,assign,ALPHABET,BANK,Policy,menu,bank_menu,prompt,brief,request
import json
import time
import torch


def texts(world):
    banking=world=="bank"
    d=json.loads((stage(58 if banking else 69)/"inputs.json").read_text())
    words=[row["text"] for block in d["train"] for row in block]
    return (bank_menu if banking else menu)(d["terms"]),words


@torch.no_grad()
def main():
    runs=json.loads((HERE/"inputs.json").read_text())
    job=Job(HERE,ALPHABET)
    job.cost["updates"]=[]
    records=[]
    for seed,signals in zip(SEEDS,runs,strict=True):
        world=corpus(seed)
        assign(job,BANK if world=="bank" else ALPHABET)
        head,requests=texts(world)
        policies={a:Policy(a) for a in ARMS}
        times=[]
        for t,ids in enumerate(stream(seed)):
            long=[prompt(head,requests[i]) for i in ids]
            short=[brief(requests[i]) for i in ids]
            rows,observe=request(job,policies,f"{seed}_{t}",t,long,short)
            records.extend([seed,t,i,*v] for i,v in zip(ids,rows,strict=True))
            assert set(signals[t])=={"table","receipts"}
            info=observe(signals[t])
            del observe
            times.append(info)
            print("observed",seed,t,len(ids),info["single"]["retained"],round(time.monotonic()-job.start,2),flush=True)
        job.cost["updates"].append(times)
        del policies
    job.end(records)


if __name__=="__main__":
    main()
