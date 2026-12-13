"""One-card numerical training. A branch may read only previously committed support batches."""
from pathlib import Path
import sys
import time
import random
from itertools import permutations
import json
import gzip
import torch
import numpy as np
from observations import HERE,ROOT,Readouts,dialogs,exams,ALL,DIRECT

ARMS=("Base","H","M","Both","Fixed","Independent","Local","Value","Shift")
LIFETIME=("before","after","final")


def orders(n):
    ids=list(range(n))
    random.Random(11402).shuffle(ids)
    return [s[i:]+s[:i] for s in (ids,ids[::-1]) for i in range(n)]


def trial(t,mask):
    h=t.propose_h(mask)
    return [(mask,DIRECT),(mask,h),(mask|t.bit,DIRECT),(mask|t.bit,h)]


def compare(t,candidates,pending):
    # No probe outcome is accessed until all the corresponding predictions exist.
    y=[t.output(w,h,1) for w,h in candidates]
    prior=[t.output(w,DIRECT,1) for w in pending] if pending else []
    r=np.array([t.feedback(v).mean() for v in y])
    transfer=float((t.feedback(prior[1])-t.feedback(prior[0])).mean()) if prior else None
    features=np.array([1.,float(bool(candidates[0][0])),r[2]-r[0],r[3]-r[1],
                       r[1]-r[0],r[0],np.mean(y[0]!=y[2])])
    return r,features,transfer


def stream(tasks,order,arm,forced=None):
    state=0
    g=np.eye(7)
    b=np.zeros(7)
    pending=None
    feature=None
    record=[]
    for pos,i in enumerate(order):
        t=tasks[i]
        start=0 if arm=="Independent" else state
        row=dict(task=i,start=start)
        assert not (start&t.bit)
        if arm=="Fixed":
            pick=0
            final=(0,ALL)
        elif arm in ("Base","H","M","Both","Shift"):
            pick=int(forced[pos]) if forced is not None else ARMS.index(arm)
            final=(start|t.bit if pick&2 else start,t.propose_h(start) if pick&1 else DIRECT)
        else:
            candidates=trial(t,start)
            r,x,d=compare(t,candidates,pending)
            if d is not None:
                # d labels the PREVIOUS experience, never the current one.
                assert arm=="Value" and feature is not None
                g+=np.outer(feature,feature)
                b+=feature*d
            future=float(x@np.linalg.solve(g,b)) if arm=="Value" else 0.
            score=r+np.array([0.,0.,future,future])
            pick=int(score.argmax())
            final=candidates[pick]
            if arm=="Value":
                pending=(start,start|t.bit)
                feature=x
            row.update(proxy=r.tolist(),features=x.tolist(),settled=d,forecast=future)
        state,h=final
        row.update(action=pick,mask=state,h=h)
        record.append(row)
    for row in record:
        row["final"]=row["mask"] if arm=="Independent" else state
    return record


def deploy(tasks,runs,order):
    # This routine does not fit selectors. Test outputs never flow back into stream().
    out=[]
    for name in ARMS:
        stage=[]
        for row in runs[name]:
            t=tasks[row["task"]]
            start=row["start"]
            h0=ALL if name=="Fixed" else DIRECT
            stage.append(np.stack([t.output(start,h0,2),t.output(row["mask"],row["h"],2),
                                   t.output(row["final"],row["h"],2)]))
        out.append(np.concatenate(stage,1))
    candidates=[]
    lag=[]
    for j,row in enumerate(runs["Value"]):
        t=tasks[row["task"]]
        candidates.append(np.stack([t.output(w,h,2) for w,h in trial(t,row["start"])]))
        if j:
            prev=runs["Value"][j-1]
            pair=(prev["start"],prev["start"]|tasks[prev["task"]].bit)
        else:
            pair=(0,0)
        lag.append(np.stack([t.output(m,DIRECT,2) for m in pair]))
    return tuple(a.astype(np.uint8) for a in (np.stack(out),np.concatenate(candidates,1),np.concatenate(lag,1)))


def check_paths(runs,order):
    for a,rows in runs.items():
        for j,row in enumerate(rows):
            assert row["task"]==order[j]
            assert row["start"]== (rows[j-1]["mask"] if j and a!="Independent" else 0)
            assert not row["mask"] & sum(1<<i for i in order[j+1:])
    assert sorted(r["action"] for r in runs["Value"])==sorted(r["action"] for r in runs["Shift"])
    assert runs["Value"][0]["action"]==runs["Local"][0]["action"]==runs["Independent"][0]["action"]


def audit_pack(tasks,bank,runs,order,prefix):
    # Predetermined subset of direct model-only outputs for an independent native-path check.
    m=runs["M"][-1]["final"]
    out={"w":bank.fit(m).cpu().numpy()}
    ids=[]
    pred=[]
    for i in order:
        t=tasks[i]
        idx=t.indices if t.kind=="exam" else t.packets[2].ids
        ids.extend(idx[:64])
        pred.extend(t.output(m,DIRECT,2)[:64])
    out.update(ids=np.array(ids),pred=np.array(pred))
    np.savez(HERE/(prefix+"_audit.npz"),**out)


def run(tasks,seqs,prefix,num,device,bank):
    local=[]
    logs=[]
    clock=time.monotonic()
    for j,seq in enumerate(seqs):
        order=list(seq)
        runs={a:stream(tasks,order,a) for a in ARMS[:-1]}
        decisions=[z["action"] for z in runs["Value"]]
        runs["Shift"]=stream(tasks,order,"Shift",decisions[-1:]+decisions[:-1])
        check_paths(runs,order)
        local.append(deploy(tasks,runs,order))
        logs.append(dict(order=order,paths=runs))
        if j==0 and num==0 and prefix in ("dialog","core"):
            audit_pack(tasks,bank,runs,order,prefix)
    total=tuple(np.stack(k) for k in zip(*local,strict=True))
    packed=HERE/f"{prefix}_{num}.npz"
    with packed.with_suffix(".pending").open("wb") as f:
        np.savez_compressed(f,main=total[0],branch=total[1],prior=total[2])
    packed.with_suffix(".pending").replace(packed)
    with gzip.open(HERE/f"{prefix}_{num}.json.gz","wt") as f:
        json.dump(logs,f,separators=(",",":"),allow_nan=False)
    info=dict(group=prefix,num=num,flows=len(seqs),seconds=time.monotonic()-clock,subsets=bank.solves)
    print("sealed",prefix,num,len(seqs),bank.solves,round(info["seconds"],2),flush=True)
    return info


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1
    assert not any((HERE/n).exists() for n in ("complete.json","labels.json","local_ids.json","observer.json"))
    device="cuda"
    start=time.monotonic()
    notes=[]
    dgroups,positions=dialogs(ROOT/"trial114",device)
    np.savez_compressed(HERE/"position.npz",rows=positions)
    for group,tasks in enumerate(dgroups):
        bank=Readouts(tasks,device)
        notes.append(run(tasks,orders(len(tasks)),"dialog",group,device,bank))
        bank.release()
    del tasks,bank,dgroups
    for i,tasks in enumerate(exams(ROOT/"trial116",device)):
        bank=Readouts(tasks,device)
        for n,prefix in ((3,"core"),(4,"four")):
            notes.append(run(tasks,list(permutations(range(n))),prefix,i,device,bank))
        bank.release()
    info=dict(arms=ARMS,stages=LIFETIME,parts=notes,peak=torch.cuda.max_memory_allocated(),
              seconds=time.monotonic()-start,device=torch.cuda.get_device_name())
    (HERE/"complete.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    main()
