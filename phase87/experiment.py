"""Each stream is independent. Probes are read-only and never become historical evidence."""
from case87 import HERE,stage,SCENES,SEEDS,N,D,probes
from read87 import Transfer
from memory84 import frozen
import sys
import json
import time
import torch
sys.path.insert(0,str(stage(69)))
from multiview import ALPHABET,Job,prompt,menu,support


def tick():
    torch.cuda.synchronize()
    return time.monotonic()


@torch.no_grad()
def main():
    packet=json.loads((HERE/"inputs.json").read_text())
    head=menu(packet["terms"])
    texts=[prompt(head,s) for s in packet["words"]]
    assert len(texts)==N+D and len(packet["flows"])==len(SCENES)
    job=Job(HERE,ALPHABET)
    rows=[]
    job.cost.update(streams=[],read=0.,update=0.)
    for k,plans in enumerate(packet["flows"]):
        for seed,flow in zip(SEEDS,plans,strict=True):
            model=Transfer()
            trace=[]
            seen=set()
            for t,b in enumerate(flow["batches"]):
                ids=b["ids"]
                assert not seen.intersection(ids) and max(ids)<N
                seen.update(ids)
                qs=[texts[i] for i in ids]
                d=frozen(job,f"input_{k}_{seed}_{t}",qs)
                tic=tick()
                result,flags,control=model.before(job,d)
                job.cost["read"]+=tick()-tic
                ref=[-1]*len(ids)
                if seed==SEEDS[0]:
                    if not t:
                        ref=d["y"].tolist()
                    else:
                        raw,ref=job.forward(f"verify_{k}_{seed}_{t}",qs,control)
                        assert control.i==len(ids)==len(ref)
                        del raw
                tic=tick()
                mask=support(b["receipt"],b["table"],d["x"].device)
                write,note=model.after(d,mask)
                job.cost["update"]+=tick()-tic
                trace.append(note)
                out=torch.cat([result,flags,write[:,None]],1).tolist()
                rows.extend([k,seed,t,-1,i,*r,h] for i,r,h in zip(ids,out,ref,strict=True))
                for mark,section in probes(SCENES[k],seed,t):
                    check=flow["check"][section]
                    assert min(check)>=N
                    probe=frozen(job,f"probe_{k}_{mark}_{section}",[texts[i] for i in check])
                    tic=tick()
                    result,flags,_=model.before(job,probe)
                    model.discard_read()
                    job.cost["read"]+=tick()-tic
                    out=torch.cat([result,flags],1).tolist()
                    rows.extend([k,seed,section,mark,i,*r,-1,-1] for i,r in zip(check,out,strict=True))
                if (t+1)%10==0:
                    print("round",k,seed,t,len(seen),round(tick()-job.start,2),flush=True)
            assert len(seen)==N
            job.cost["streams"].append(trace)
            del model,control
    job.end(rows)


if __name__=="__main__":
    main()
