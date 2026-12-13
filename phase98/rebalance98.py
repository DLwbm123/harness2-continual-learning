"""One live update per arm. Four temporary updates use strictly equal numbers in matched arms."""
from plan98 import Allocator,ARMS,TRIO,PAIR,SEEDS,FEW,MATCHED,stream,world
from loop94 import start,stamp,Learner,Cached
from copy import deepcopy
import torch
import json
import time


class Receiver(Learner):
    def __init__(self,arm,seed):
        super().__init__("current",seed)
        self.control=Allocator(arm,seed)
        self.arm=arm

    def observe(self,t,d,feedback):
        if not t:
            return super().observe(t,d,feedback)
        x=d["x"]
        tick=stamp(x)
        pick=d["pick"]
        info=self.control.observe(t,d["rows"],d["groups"],d["approx"],d["shadow"],feedback)
        masks=self.control.subsets(pick,d["groups"]) if t<=5 else []
        indices=torch.tensor(pick,device=x.device)
        packet={k:d["long"][k] for k in ("v","x")}
        extras=[]
        self.pending=[]
        overhead=stamp(x)-tick
        for mask in masks:
            before=stamp(x)
            if self.arm in MATCHED:
                assert len(mask)-sum(mask)==len(pick)//16
            ok=torch.tensor(mask,dtype=torch.bool,device=x.device)
            copy=deepcopy(self.state)
            a=copy.learn(t,{k:v[ok] for k,v in packet.items()},x,indices[ok],feedback)
            self.pending.append(copy.short)
            extras.append(dict(kept=sum(mask),retained=a["retained"],seconds=stamp(x)-before,fallback=False))
            del copy
        state=self.state.learn(t,packet,x,indices,feedback)
        return dict(state,control=info,checkpoints=extras,overhead=overhead+d["overhead"])


def episode(source,arms,seed,book,rows):
    models={a:Receiver(a,seed) for a in arms}
    report=[]
    for t,ids in enumerate(stream(seed)):
        tag=f"{seed}_{t}"
        if t:
            decisions={a:m.predict(source,tag+"_"+a,t,ids) for a,m in models.items()}
        else:
            cold=start(source,tag,ids)
            decisions={a:cold for a in arms}
        rows.extend([seed,t,i,*payload] for i,payload in
                    zip(ids,zip(*(d["record"] for d in decisions.values()),strict=True),strict=True))
        report.append({a:m.observe(t,decisions[a],book[t]) for a,m in models.items()})
        del decisions
        print("sealed",seed,t,len(ids),round(time.time(),1),flush=True)
    return report


@torch.no_grad()
def run(here,job=None,native_source=None):
    tick=time.monotonic()
    inputs=json.loads((here/"inputs.json").read_text())
    seeds=tuple(inputs["seeds"])
    arms=tuple(inputs["arms"])
    assert seeds==(SEEDS if job is None else FEW)
    assert arms==ARMS if job is None else arms in (PAIR,TRIO)
    assert not (here/"labels.json").exists() and not (here/"complete.json").exists()
    log=[]
    cost=dict(parts=[]) if job is None else job.cost
    cost.update(steps=[],seeds=list(seeds),arms=list(arms),native=job is not None)
    last=None
    for seed,book in zip(seeds,inputs["books"],strict=True):
        w=world(seed)
        if w!=last:
            source=Cached(w) if job is None else native_source(w,job)
            last=w
        cost["steps"].append(episode(source,arms,seed,book,log))
    if job is not None:
        job.end(log)
    else:
        with (here/"decisions.jsonl").open("w") as f:
            for row in log:
                f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        cost.update(seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated())
        (here/"complete.json").write_text(json.dumps(cost,indent=2)+"\n")
