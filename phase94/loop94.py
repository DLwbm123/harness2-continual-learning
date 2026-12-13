"""One-way access to the long view. All predictions are sealed before calling observe()."""
from plan94 import (Planner,Thresholds,SEEDS,PAIRS,FEW,ACTIVE,ARMS,DELAYED,GROUPS,stage,
                    SIZE,world,stream,deliver,schedule)
from online import Policy,stamp
from copy import deepcopy
import torch
import json
import time


def score(x,w):
    z=x@w
    top=z.topk(2,dim=1).values
    return z.argmax(1).tolist(),(top[:,0]-top[:,1]).tolist()


class Cached:
    native=False

    def __init__(self,w,device="cuda"):
        self.device=device
        self.views={}
        for role in ("short","long"):
            parts=[]
            for t in range(7):
                if w=="bank":
                    f=stage(60)/f"block{t}.pt" if role=="long" else stage(64)/f"short{t}.pt"
                else:
                    f=stage(69)/f"record{t}_{role}.pt"
                pack=torch.load(f,map_location=device,weights_only=True)
                parts.append({k:pack[k] for k in ("x","v","y")})
                del pack
            data={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
            assert data["x"].shape==(SIZE[w],2048)
            assert data["v"].shape==(SIZE[w],77 if w=="bank" else 150)
            self.views[role]=data

    def get(self,tag,ids,pick,weight):
        view=self.views["short" if pick is None else "long"]
        ix=torch.tensor(ids,device=self.device)
        if pick is not None:
            assert len(set(pick))==len(pick) and min(pick)>=0 and max(pick)<len(ids)
            ix=ix[pick]
        packet={k:view[k].index_select(0,ix) for k in ("x","v")}
        if weight is None:
            packet["words"]=view["y"][ix].tolist()
        return packet


def start(source,tag,ids):
    short=source.get(tag+"_short",ids,None,None)
    pick=list(range(len(ids)))
    long=source.get(tag+"_long",ids,pick,None)
    rows=[[s,l,None,None,1,l] for s,l in zip(short["words"],long["words"],strict=True)]
    return dict(rows=rows,record=rows,pick=pick,x=short["x"],long=long,overhead=0.)


def combine(s,gaps,l,other,pick,gate):
    trace=[[y,None,z,None] for y,z in zip(s,gaps,strict=True)]
    for i,a,b in zip(pick,l,other,strict=True):
        trace[i][1]=a
        trace[i][3]=b
    return deliver(trace,gate)


class Learner:
    def __init__(self,arm,seed):
        self.control=Planner(arm,seed)
        self.arm=arm
        self.state=Policy("single")
        self.pending=[]

    def predict(self,source,tag,t,ids):
        short=source.get(tag+"_short",ids,None,self.state.short)
        x=short["x"]
        tick=stamp(x)
        approx,gaps=score(x,self.state.short)
        pick,groups=self.control.choose(t,gaps)
        pred=[(x@w).argmax(1).tolist() for w in self.pending]
        elapsed=stamp(x)-tick
        packet=source.get(tag+"_long",ids,pick,self.state.long)
        tick=stamp(x)
        alt,other=score(packet["x"],self.state.long)
        s=short["words"] if source.native else approx
        l=packet["words"] if source.native else alt
        rows=combine(s,gaps,l,other,pick,self.control.gate)
        extra=[[] for _ in rows]
        if source.native:
            extra=[[a,None] for a in approx]
            for i,a in zip(pick,alt,strict=True):
                extra[i][1]=a
        for block in pred:
            for r,a in zip(extra,block,strict=True):
                r.append(a)
        record=[r+e for r,e in zip(rows,extra,strict=True)]
        return dict(rows=rows,record=record,pick=pick,x=x,long=packet,groups=groups,
                    approx=approx,shadow=pred,overhead=elapsed+stamp(x)-tick)

    def observe(self,t,decision,feedback):
        assert set(feedback)=={"table","receipts"}
        x=decision["x"]
        tick=stamp(x)
        rows=decision["rows"]
        pick=decision["pick"]
        packet=decision["long"]
        data={k:packet[k] for k in ("x","v")}
        selected=torch.tensor(pick,device=x.device,dtype=torch.long)
        stats={}
        if t:
            groups=decision["groups"]
            stats=self.control.close(t,rows,groups,decision["approx"],decision["shadow"][:4],feedback)
        self.pending=[]
        control_seconds=stamp(x)-tick
        partial=[]
        if 1<=t<=5 and self.arm in DELAYED:
            actions=[[groups[i]!=g for i in pick] for g in GROUPS]
            if self.arm=="both":
                actions.append([bool(rows[i][4]) for i in pick])
            for keep in actions:
                # A shadow has no prior shadow state, no subsequent influence on policy weights,
                # and is fitted before the actual observation is applied to the live parameters.
                begin=stamp(x)
                clone=deepcopy(self.state)
                count=sum(keep)
                fallback=t==1 and count<8
                if fallback:
                    clone.strategy="keep"
                keep=torch.tensor(keep,dtype=torch.bool,device=x.device)
                d=clone.learn(t,{k:y[keep] for k,y in data.items()},x,selected[keep],feedback)
                self.pending.append(clone.short)
                partial.append(dict(kept=count,fallback=fallback,retained=d["retained"],
                                    seconds=stamp(x)-begin))
                del clone
        update=self.state.learn(t,data,x,selected,feedback)
        if len(partial)==5 and partial[-1]["kept"]==len(pick):
            assert torch.allclose(self.state.short,self.pending[-1],atol=1.e-6,rtol=1.e-5)
        return dict(update,control=stats,checkpoints=partial,
                    overhead=decision["overhead"]+control_seconds)


def cross(source,ids,initial,student,t,actual):
    """Three alternate deployments, isolated from the learner. The fourth is already logged."""
    assert not source.native
    x=actual["x"]
    s0,g0=score(x,initial[0])
    g1=[v[2] for v in actual["rows"]]
    p0=schedule(student.control.seed,t,g0,[0.]*4,"low")[0]
    p1=student.control.choose(t,g0)[0]
    p2=schedule(student.control.seed,t,g1,[0.]*4,"low")[0]
    cols=[[s,g,None,None,None] for s,g in zip(s0,g0,strict=True)]
    for j,(p,w) in enumerate(((p0,initial[1]),(p1,initial[1]),(p2,student.state.long))):
        long=source.get("audit",ids,p,w)
        words,margin=score(long["x"],w)
        for i,l,b in zip(p,words,margin,strict=True):
            cols[i][j+2]=[l,b]
    return cols


def episode(source,seed,feedback,log):
    arms=ACTIVE if source.native else ARMS
    methods={a:Learner(a,seed) for a in arms}
    steps=[]
    for t,ids in enumerate(stream(seed)):
        tag=f"{seed}_{t}"
        if not t:
            cold=start(source,tag,ids)
            decisions={a:cold for a in arms}
        else:
            decisions={a:m.predict(source,tag+"_"+a,t,ids) for a,m in methods.items()}
        extra=[None]*len(ids)
        audit_seconds=0.
        if not source.native and t>=3:
            tick=stamp(decisions["both"]["x"])
            extra=cross(source,ids,initial,methods["both"],t,decisions["both"])
            audit_seconds=stamp(decisions["both"]["x"])-tick
        log.extend([seed,t,i,*r,ex] for i,r,ex in zip(ids,zip(*(d["record"] for d in decisions.values()),
                   strict=True),extra,strict=True))
        # Only this line accesses the current receipts.
        report={a:m.observe(t,decisions[a],feedback[t]) for a,m in methods.items()}
        if not t and not source.native:
            initial=(methods["both"].state.short,methods["both"].state.long)
        steps.append(dict(methods=report,audit_seconds=audit_seconds,
                          extra_views=3*(len(ids)//5) if not source.native and t>=3 else 0))
        del decisions
        print("sealed",seed,t,len(ids),round(time.time(),1),flush=True)
    return steps


@torch.no_grad()
def run(here,job=None,native_source=None):
    tick=time.monotonic()
    signals=json.loads((here/"inputs.json").read_text())
    seeds=tuple(signals["seeds"])
    assert seeds==SEEDS if job is None else seeds in (PAIRS,FEW)
    assert not (here/"labels.json").exists()
    assert not (here/"complete.json").exists()
    log=[]
    cost=dict(parts=[]) if job is None else job.cost
    cost.update(steps=[],seeds=list(seeds),native=job is not None)
    last=None
    for seed,book in zip(seeds,signals["books"],strict=True):
        w=world(seed)
        if w!=last:
            source=Cached(w) if job is None else native_source(w,job)
            last=w
        cost["steps"].append(episode(source,seed,book,log))
    if job is not None:
        job.end(log)
    else:
        with (here/"decisions.jsonl").open("w") as f:
            for r in log:
                f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
        cost.update(seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated())
        (here/"complete.json").write_text(json.dumps(cost,indent=2)+"\n")
