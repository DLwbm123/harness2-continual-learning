"""Replay limited access to history, then run the actual native short and two-pass workflows."""
import torch
import time
import json
import gc
from scheme import HERE,ARMS,SEEDS,sequence
from acquire import (Archive,Cycle,Job,Direct,ALPHABET,prompt,brief,menu,initial_scores,readout)


def trial(job,cycle,short,long):
    n=len(short)
    rows=[dict(seed=cycle.seed,step=7,idx=i,p=[],q=[],use=0) for i in range(n)]
    rounding={}
    for i,(a,v) in enumerate(cycle.views.items()):
        ws=readout(v.w)
        wl=readout(v.teacher)
        edit=Direct(job,ws)
        feats,first=job.forward(f"{cycle.seed}_{a}",short,edit)
        rounding[a]=sum(i!=j for i,j in zip(first,edit.pred,strict=True))
        values=(initial_scores(feats,job.u)[0]@ws).topk(2,dim=1).values
        selected=(values[:,0]-values[:,1]).argsort(stable=True)[:n//5].sort().values.tolist()
        del feats
        second=first.copy()
        feats,replace=job.forward(f"{cycle.seed}_{a}_again",[long[j] for j in selected],Direct(job,wl))
        for j,label in zip(selected,replace,strict=True):
            rows[j]["use"]|=1<<i
            second[j]=label
        del feats
        for row,b,c in zip(rows,first,second,strict=True):
            row["p"].append(b)
            row["q"].append(c)
    return rows,rounding


def play(job,store,seed,stream,short,long):
    cycle=Cycle(job.u.device,seed)
    start=time.monotonic()
    history,updates=[],[]
    for t,(idx,feedback) in enumerate(zip(sequence(seed),stream,strict=True)):
        assert set(feedback)=={"table","queue"} and len(feedback["table"])==77
        ids=torch.tensor(idx,device=job.u.device)
        log=cycle.request(store,t,ids,feedback["table"])
        for i,p in zip(idx,log.tolist(),strict=True):
            history.append(dict(seed=seed,step=t,idx=i,p=[q[0] for q in p],
                                q=[q[1] for q in p],use=sum(q[2]<<j for j,q in enumerate(p))))
        updates.append(cycle.consolidate(t,feedback["queue"],feedback["table"]))
        print("consolidated",seed,t,updates[-1]["projected"],flush=True)
    latest=torch.stack([v.labels_for_export() for v in cycle.views.values()],1)
    for r,y in zip(history,latest.tolist(),strict=True):
        r["label"]=y
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    test,rounding=trial(job,cycle,short,long)
    return history+test,dict(seed=seed,learner=elapsed,updates=updates,rounding=rounding)


@torch.no_grad()
def main():
    data=json.loads((HERE/"inputs.json").read_text())
    assert set(data)=={"terms","test","streams"} and len(data["test"])==924
    prefix=menu(data["terms"])
    short=[brief(x) for x in data["test"]]
    long=[prompt(prefix,x) for x in data["test"]]
    job=Job(HERE,ALPHABET)
    store=Archive(job.u.device)
    rows=[]
    job.cost.update(replays=[])
    for seed,stream in zip(SEEDS,data["streams"],strict=True):
        results,record=play(job,store,seed,stream,short,long)
        rows.extend(results)
        job.cost["replays"].append(record)
        gc.collect()
    job.end(rows)


if __name__=="__main__":
    main()
