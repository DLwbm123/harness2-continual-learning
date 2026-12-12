"""Replay all arms on fixed long-view representations on a single device."""
from scopes import Loop,support,cache
from config import SEEDS,WORLDS,HERE
import torch
import json
import time


@torch.no_grad()
def main():
    start=time.monotonic()
    assert torch.cuda.device_count()==1
    x,v,y=cache("cuda")
    assert len(x)==len(v)==len(y)==9048
    tasks=json.loads((HERE/"inputs.json").read_text())
    detail=[]
    with (HERE/"decisions.jsonl").open("x") as fp:
        for k,world in enumerate(WORLDS):
            for seed,stream in zip(SEEDS,tasks[k],strict=True):
                loop=Loop()
                costs=[]
                used=set()
                for t,batch in enumerate(stream):
                    assert set(batch)=={"ids","receipt","table"}
                    ids=batch["ids"]
                    assert not used.intersection(ids) and len(ids)==len(set(ids))
                    used.update(ids)
                    xb,vb,yb=x[ids],v[ids],y[ids]
                    before=loop.before(xb,vb,yb)
                    fp.write("".join(json.dumps([k,seed,t,i,*r],separators=(",",":"))+"\n"
                                     for i,r in zip(ids,before.tolist(),strict=True)))
                    mask=support(batch["receipt"],batch["table"],x.device)
                    costs.append(loop.after(xb,vb,yb,mask))
                assert len(used)==9048 and len(costs)==21
                detail.append(costs)
                print("processed",k,seed,len(loop.rooms),round(time.monotonic()-start,1),flush=True)
                del loop
    cost=dict(seconds=time.monotonic()-start,parts=[],updates=detail,cached=len(x),peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(cost)+"\n")


if __name__=="__main__":
    main()
