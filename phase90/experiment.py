"""Hands only training batches to the model. No lookahead at the probe or later versions."""
from rules90 import HERE,stage,SEEDS,SCENES,N
from transfer90 import Model
from memory84 import frozen
import sys
import torch
import time
import json
sys.path.insert(0,str(stage(69)))
from multiview import ALPHABET,Job,prompt,menu,support


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


@torch.no_grad()
def main():
    packet=json.loads((stage(87)/"inputs.json").read_text())
    head=menu(packet["terms"])
    texts=[prompt(head,t) for t in packet["words"][:N]]
    job=Job(HERE,ALPHABET)
    job.cost.update(traces=[],read=0.,update=0.)
    logs=[]
    assert len(packet["flows"])==len(SCENES)
    for k,plans in enumerate(packet["flows"]):
        for seed,flow in zip(SEEDS,plans,strict=True):
            model=Model()
            notes=[]
            seen=set()
            for t,b in enumerate(flow["batches"]):
                ids=b["ids"]
                assert not seen.intersection(ids)
                seen.update(ids)
                qs=[texts[i] for i in ids]
                d=frozen(job,f"input_{k}_{seed}_{t}",qs)
                start=clock()
                answers,flags,layer=model.before(job,d)
                job.cost["read"]+=clock()-start
                ref=[-1]*len(qs)
                if seed==SEEDS[0]:
                    if not t:
                        ref=d["y"].tolist()
                    else:
                        raw,ref=job.forward(f"check_{k}_{t}",qs,layer)
                        assert layer.i==len(qs)==len(ref)
                        del raw
                start=clock()
                mask=support(b["receipt"],b["table"],job.u.device)
                write,state=model.after(d,mask)
                job.cost["update"]+=clock()-start
                notes.append(state)
                values=torch.cat((answers,flags,write[:,None]),1).tolist()
                logs.extend([k,seed,t,i,*pred,j] for i,pred,j in zip(ids,values,ref,strict=True))
                if (t+1)%10==0:
                    print("batch",k,seed,t,len(seen),round(clock()-job.start,2),flush=True)
            assert len(seen)==N
            job.cost["traces"].append(notes)
            del model,layer
    job.end(logs)


if __name__=="__main__":
    main()
