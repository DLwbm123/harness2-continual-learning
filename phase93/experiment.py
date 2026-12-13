"""Read all and active parameters before observing any feedback. A fallback is for one user only."""
from policy93 import HERE,stage,SEEDS,LENGTHS,older,conflict
import torch
import numpy as np
import json
old=older("experiment")
from switch88 import infer


def deploy(job,rooms,shared,d):
    v=old.Compile(rooms,d,shared)
    hist=torch.stack([r.h for r in rooms]).cpu().numpy()
    support=[r.theta.tolist() for r in rooms]
    raw=d["y"].cpu().numpy()
    pre,post,_,_=infer(raw,hist)
    path=pre|post
    full=np.full_like(raw,(1<<len(rooms))-1)
    broad=v.apply(job,full)[0]
    active=v.apply(job,path)[0]
    counts=hist.tolist()
    frozen=[conflict(counts,int(z),int(s)) for z,s in zip(raw,path,strict=True)]
    gate=[conflict(support,k,int(s)) for k,s in zip(broad.tolist(),path,strict=True)]
    route=np.where(np.asarray(gate),full,path)
    pred,head=v.apply(job,route)
    use=torch.as_tensor(gate,device=active.device)
    assert torch.equal(pred,torch.where(use,broad,active))
    answers=torch.stack((d["y"],broad,active,pred),dim=1).tolist()
    meta=dict(solves=v.solves,used=len(v.weights),
              bytes=sum(q.numel()*q.element_size() for q in v.weights.values()))
    return answers,path.tolist(),frozen,gate,head,meta


@torch.no_grad()
def main():
    packet=json.loads((stage(58)/"inputs.json").read_text())
    menu=old.check(packet)
    texts=[old.prompt(menu,r["text"]) for b in packet["train"] for r in b]
    plans=json.loads((HERE/"inputs.json").read_text())
    job=old.Job(HERE,old.ALPHABET)
    job.cost.update(build=[],streams=[])
    logs=[]
    for seed,plan in zip(SEEDS,plans,strict=True):
        start=old.now()
        rooms,shared,info=old.rebuild(job,seed,plan["history"],logs)
        info.update(seconds=old.now()-start,counts=[r.theta.tolist() for r in rooms])
        job.cost["build"].append(info)
        assert len(plan["orders"])==len(LENGTHS)
        for k,ids in enumerate(plan["orders"]):
            asks=[texts[i] for i in ids]
            d=old.frozen(job,f"input_{seed}_{k}",asks)
            start=old.now()
            y,path,b,c,head,stats=deploy(job,rooms,shared,d)
            stats["seconds"]=old.now()-start
            job.cost["streams"].append(stats)
            ref=[-1]*len(ids)
            if seed==SEEDS[0]:
                raw,ref=job.forward(f"check_{seed}_{k}",asks,head)
                assert head.i==len(ids)==len(ref)
                del raw
            logs.extend([k,seed,j,i,*pred,tag,int(first),int(second),real] for j,(i,pred,tag,first,second,real)
                        in enumerate(zip(ids,y,path,b,c,ref,strict=True)))
            print("trial",seed,k,len(ids),round(old.now()-job.start,2),flush=True)
            del d,head
    job.end(logs)


if __name__=="__main__":
    main()
