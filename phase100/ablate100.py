"""Refit one step with either or both types of previously unadopted material."""
from plan100 import HERE,ARMS,SEEDS,world,stream,stage,split,recorded
from loop94 import Cached,Policy,stamp
from copy import deepcopy
import torch
import time
import json


def replay(seed,source,events,reference,log):
    live=Policy("single")
    details=[]
    prior={}
    for t,ids in enumerate(stream(seed)):
        old=[next(reference) for _ in ids]
        assert all(r[:3]==[seed,t,i] for r,i in zip(old,ids,strict=True))
        rows=[r[3] for r in old]
        x=source.get("short",ids,None,live.short)["x"]
        if t>=2:
            answers=[(x@prior[a]).argmax(1).tolist() for a in ARMS]
            assert answers[ARMS.index("all")]==[r[0] for r in rows]
            assert answers[ARMS.index("base")]==[r[-1] for r in rows]
            log.extend([seed,t,i,*v] for i,v in zip(ids,zip(*answers,strict=True),strict=True))
        if t==6:
            break
        prior={}
        if t:
            choices,info=split(seed,t,rows)
        else:
            choices={"all":list(range(len(ids)))}
            info=dict(total=len(ids))
        bought=choices["all"]
        packet=source.get("long",ids,bought,live.long)
        where={i:j for j,i in enumerate(bought)}
        cache={}
        costs={}
        # The live history changes last. Every other solve starts with the same old state.
        for a in (*[k for k in choices if k!="all"],"all"):
            index=choices[a]
            key=tuple(index)
            if key in cache and a!="all":
                prior[a]=prior[cache[key]]
                costs[a]=dict(shared=cache[key],seconds=0.,retained=costs[cache[key]]["retained"])
                continue
            tick=stamp(x)
            actor=live if a=="all" else deepcopy(live)
            if t==1 and len(index)<8:
                actor.strategy="keep"
            sub=torch.tensor([where[i] for i in index],device=x.device,dtype=torch.long)
            values={k:packet[k][sub] for k in ("x","v")}
            stats=actor.learn(t,values,x,torch.tensor(index,dtype=torch.long,device=x.device),events[t])
            costs[a]=dict(shared=None,seconds=stamp(x)-tick,retained=stats["retained"])
            prior[a]=actor.short
            cache[key]=a
            del actor
        details.append(dict(source=info,cost=costs))
        print("updated",seed,t,round(time.time(),1),flush=True)
    return details


@torch.no_grad()
def main():
    tic=time.monotonic()
    assert not (HERE/"labels.json").exists() and not (HERE/"complete.json").exists()
    old=stage(94)
    inputs=json.loads((old/"inputs.json").read_text())
    assert tuple(inputs["seeds"])==SEEDS
    history=recorded(old/"decisions.jsonl")
    last=None
    rows=[]
    steps=[]
    for seed,book in zip(SEEDS,inputs["books"],strict=True):
        w=world(seed)
        if w!=last:
            source=Cached(w)
            last=w
        steps.append(replay(seed,source,book,history,rows))
    assert next(history,None) is None
    with (HERE/"decisions.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row,separators=(",",":"))+"\n")
    cost=dict(steps=steps,seeds=list(SEEDS),seconds=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(cost,indent=2)+"\n")
