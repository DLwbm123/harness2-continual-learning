"""Matched one-step teaching with a common receiver and different selection policies."""
from plan96 import (ARMS,MAIN,SEEDS,FEW,HISTORIES,HISTORY,stream,world,stage,
                    propose,chosen,lowest,Thresholds)
from loop94 import Policy,score,start,combine,Cached,stamp
from copy import deepcopy
import json
import time
import torch


def references(path,seeds):
    with path.open() as f:
        for z in f:
            row=json.loads(z)
            if row[0] in seeds:
                yield row


def guess(packet,weight):
    pred,gaps=score(packet["x"],weight)
    return packet.get("words",pred),gaps


def answer(source,tag,ids,short,pick,model,gate):
    packet=source.get(tag,ids,pick,model.long)
    words,margin=guess(packet,model.long)
    rows=combine(*short,words,margin,pick,gate)
    return dict(long=packet,pick=pick,rows=rows)


def update(model,t,x,decision,receipt):
    assert set(receipt)=={"table","receipts"}
    packet={k:decision["long"][k] for k in ("x","v")}
    pick=torch.tensor(decision["pick"],device=x.device,dtype=torch.long)
    return model.learn(t,packet,x,pick,receipt)


def hints_for(x,initial,previous,models,existing):
    _,warm=score(x,initial)
    y,now=score(x,models["fresh"].short)
    z,prev=score(x,previous)
    _,instant=score(x,models["instant"].short)
    ask=[int(r[1] is not None) for r in existing["fresh"]["rows"]]
    return [list(r) for r in zip(warm,now,prev,instant,y,z,ask,strict=True)]


def run_order(source,seed,feedback,log,reference):
    native=source.native
    arms=MAIN if native else ARMS
    roles=["own"] if native else list(HISTORIES)
    models={k:Policy("single") for k in roles}
    gates={k:Thresholds() for k in roles}
    pending={}
    steps=[]
    for t,ids in enumerate(stream(seed)):
        name=f"{seed}_{t}"
        n=len(ids)
        prior=[next(reference) for _ in ids]
        assert all(r[:3]==[seed,t,i] for r,i in zip(prior,ids,strict=True))
        history={}
        actions={}
        hints=[None]*n
        extras=[[] for i in ids]
        tomorrow=[[] for i in ids]
        if t==0:
            cold=start(source,name,ids)
            history={k:cold for k in roles}
            x=cold["x"]
        else:
            own=models["own"]
            packet=source.get(name+"_short",ids,None,own.short)
            x=packet["x"]
            short=guess(packet,own.short)
            if t>=3:
                assert set(pending)==set(arms)
                predictions=[]
                for a in arms:
                    if native:
                        pred=source.get(name+"_"+a+"_next",ids,None,pending[a])["words"]
                    else:
                        pred=(x@pending[a]).argmax(1).tolist()
                    predictions.append(pred)
                tomorrow=[list(r) for r in zip(*predictions,strict=True)]
                if not native:
                    assert predictions[arms.index("own")]==short[0]
            pending={}
            history["own"]=answer(source,name+"_long",ids,short,lowest(short[1]),own,gates["own"])
            if not native:
                for k in ("fresh","instant"):
                    index=3+HISTORY.index(HISTORIES[k])
                    pick=[i for i,r in enumerate(prior) if r[index][1] is not None]
                    history[k]=answer(source,name+"_"+k+"_history",ids,score(x,models[k].short),
                                      pick,models[k],gates[k])
            if 2<=t<=5:
                if native:
                    # Only the yes/no masks are copied. No proposer predictions enter the receiver.
                    picks={a:chosen(prior,a) for a in arms}
                else:
                    hints=hints_for(x,initial,previous,models,history)
                    picks=propose(seed,t,short[1],hints)
                for a in arms:
                    assert len(picks[a])==n//5
                    actions[a]=(history["own"] if a=="own" else
                                answer(source,name+"_"+a+"_offer",ids,short,picks[a],own,gates["own"]))
                extras=[[d[1:2]+d[3:] if d[1] is not None else None for d in row]
                        for row in zip(*(actions[a]["rows"] for a in arms),strict=True)]
        if not native:
            for role,record in history.items():
                pos=3+HISTORY.index(HISTORIES[role])
                assert record["rows"]==[r[pos][:6] for r in prior],(role,seed,t)
        log.extend([seed,t,i,h,v,e,u] for i,h,v,e,u in
                   zip(ids,history["own"]["rows"],hints,extras,tomorrow,strict=True))
        # Every forecast, including all next-batch predictions from yesterday's offers, is sealed.
        receipt=feedback[t]
        costs={}
        if actions:
            for a in arms:
                if a=="own":
                    continue
                tic=stamp(x)
                student=deepcopy(models["own"])
                detail=update(student,t,x,actions[a],receipt)
                costs[a]=dict(retained=detail["retained"],seconds=stamp(x)-tic)
                pending[a]=student.short
                del student
        if not native:
            previous=models["fresh"].short
        report={}
        for role,decision in history.items():
            if t:
                gates[role].add([r[:4] for r in decision["rows"]],receipt)
            report[role]=update(models[role],t,x,decision,receipt)
        if not native:
            if t==0:
                initial=models["fresh"].short
            if actions:
                pending["own"]=models["own"].short
        steps.append(dict(history=report,offers=costs))
        print("closed",seed,t,n,round(time.time(),1),flush=True)
    return steps


@torch.no_grad()
def run(here,job=None,native_source=None):
    tick=time.monotonic()
    signals=json.loads((here/"inputs.json").read_text())
    seeds=tuple(signals["seeds"])
    assert seeds==(FEW if job is not None else SEEDS)
    assert not (here/"labels.json").exists() and not (here/"complete.json").exists()
    ref=references(stage(96 if job is not None else 94)/"decisions.jsonl",seeds)
    log=[]
    cost=dict(parts=[]) if job is None else job.cost
    cost.update(steps=[],seeds=list(seeds),native=job is not None)
    last=None
    for seed,book in zip(seeds,signals["books"],strict=True):
        w=world(seed)
        if w!=last:
            source=Cached(w) if job is None else native_source(w,job)
            last=w
        cost["steps"].append(run_order(source,seed,book,log,ref))
    assert next(ref,None) is None
    if job is not None:
        job.end(log)
    else:
        with (here/"decisions.jsonl").open("w") as f:
            for row in log:
                f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
        cost.update(seconds=time.monotonic()-tick,peak=torch.cuda.max_memory_allocated())
        (here/"complete.json").write_text(json.dumps(cost,indent=2)+"\n")
