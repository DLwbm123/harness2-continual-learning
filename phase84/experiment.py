"""Model calls follow arrival batches. Save only the private final-block training tensors."""
from plan84 import stage,HERE,SCENES,SEEDS
from memory84 import Job,Stream,frozen,check,prompt,ALPHABET,support
import torch
import json
import time


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


@torch.no_grad()
def main():
    data=json.loads((stage(58)/"inputs.json").read_text())
    flows=json.loads((HERE/"inputs.json").read_text())
    head=check(data)
    texts=[prompt(head,r["text"]) for b in data["train"] for r in b]
    job=Job(HERE,ALPHABET)
    job.cost.update(streams=[],read=0.,update=0.,cached_bytes=0)
    results=[]
    assert len(flows)==len(SCENES)
    for world,items in enumerate(flows):
        for seed,order in zip(SEEDS,items,strict=True):
            model=Stream()
            notes=[]
            cache={k:[] for k in ("main","skip","y")}
            visited=set()
            for t,b in enumerate(order):
                assert set(b)=={"ids","table","receipt"} and not visited.intersection(b["ids"])
                visited.update(b["ids"])
                qs=[texts[i] for i in b["ids"]]
                d=frozen(job,f"input_{world}_{seed}_{t}",qs)
                tic=clock()
                choices,flags,control=model.before(job,d)
                job.cost["read"]+=clock()-tic
                ref=[-1]*len(qs)
                if seed==SEEDS[0]:
                    if not t:
                        ref=d["y"].tolist()
                    else:
                        raw,ref=job.forward(f"check_{world}_{t}",qs,control)
                        assert control.i==len(ref)==len(qs)
                        del raw
                start=clock()
                mask=support(b["receipt"],b["table"],d["x"].device)
                writes,stats=model.after(d,mask)
                job.cost["update"]+=clock()-start
                notes.append(stats)
                output=torch.cat((choices,flags,writes),1).tolist()
                results.extend([world,seed,t,i,*values,result]
                               for i,values,result in zip(b["ids"],output,ref,strict=True))
                for k in cache:
                    cache[k].append(d[k].cpu())
            assert sorted(visited)==list(range(9048))
            path=HERE/f"block{world}_{seed}.pt"
            assert not path.exists()
            saved={k:torch.cat(v) for k,v in cache.items()}
            assert all(t.dtype==torch.bfloat16 for t in (saved["main"],saved["skip"]))
            torch.save(saved,path)
            job.cost["cached_bytes"]+=path.stat().st_size
            job.cost["streams"].append(notes)
            del model,saved,cache,control
            print("stream",world,seed,len(visited),round(clock()-job.start,2),flush=True)
    job.end(results)


if __name__=="__main__":
    main()
