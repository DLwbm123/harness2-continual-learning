"""The slow learner is updated only after the cohort. No structured annotations are read."""
from design89 import (stage,HERE,ARMS,VIEWS,GROUPED,POLICIES,positions,
                       definition,prompt,batches)
from temporary import Job,Slow,Binary,initial_scores,FieldHead,stamp,compute,emit
import torch
import json


def forward(job,tag,texts,adapter=None):
    raw,y=job.forward(tag,texts,adapter)
    x,v=initial_scores(raw,job.u)
    return dict(x=x,gap=v[:,0]-v[:,1],y=y,main=raw[0],skip=raw[1])


def queries(batch,specs,t):
    prompts={k:[] for k in ("long",*VIEWS)}
    ids=[]
    groups=[]
    seen={}
    for j,case in enumerate(batch):
        if len(case["turns"])<=t:
            continue
        a=case["spec"]
        desc=specs[a]
        previous,current=case["turns"][t]
        for k,field in enumerate(desc["fields"]):
            loc=desc,field,previous,current
            prompts["long"].append(prompt(*loc,True))
            prompts["name"].append(prompt(*loc,False))
            prompts["defined"].append(definition(*loc))
            ids.append((j,k))
            groups.append(seen.setdefault((a,k),len(seen)))
    return prompts,ids,groups


def deliver(job,tag,slow,qs,groups,step,test):
    views={}
    answers={}
    gaps=[]
    for a in VIEWS:
        head=slow.model[a].w
        views[a]=d=forward(job,tag+"_"+a,qs[a],Binary(job,head))
        answers[a]=d["y"]
        gaps.append((d["x"]@head[:,0]-.5).abs().tolist())
    tic=stamp()
    chosen=positions(groups,*gaps,step)
    scheduling=stamp()-tic
    check=[-1]*len(groups)
    used={}
    computed={}
    lookup={}
    for arm in POLICIES:
        base="name" if arm.startswith("name") else "defined"
        selected=chosen[arm]
        key=tuple(selected)
        if key not in lookup:
            ask=None
            full=[]
            gap=None
            if selected:
                ask=tag+"_"+arm
                teacher=forward(job,ask,[qs["long"][j] for j in selected])
                gap=teacher["gap"]
                full=teacher["y"]
            lookup[key]=(ask,full,gap)
        used[arm],full,gap=lookup[key]
        answers[arm]=views[base]["y"].copy()
        for j,v in zip(selected,full,strict=True):
            answers[arm][j]=v
        if arm not in GROUPED:
            continue
        for a in ([GROUPED[arm],"pooled"] if arm=="mix" else [GROUPED[arm]]):
            tic=stamp()
            parent=views[base]
            shared=a=="pooled"
            w=compute(parent["x"],slow.model[base].w,selected,gap,[0]*len(groups) if shared else groups)
            answers[a]=emit(job,parent,w,selected,full,groups,shared)
            computed[a]=stamp()-tic
            if test and a=="local":
                layer=FieldHead(job,w)
                _,real=job.forward(tag+"_verify",qs["defined"],layer)
                assert layer.i==len(real)==len(groups)
                query=set(selected)
                check=[-1 if j in query else value for j,value in enumerate(real)]
    # Independent frozen comparators and post-decision learner targets.
    _,answers["literal"]=job.forward(tag+"_literal",qs["defined"])
    original=forward(job,tag+"_long",qs["long"])
    answers["long"]=original["y"]
    meta=dict(groups=groups,gaps=gaps,step=step,chosen=chosen,used=used,
              scheduling=scheduling,computed=computed,check=check)
    return answers,views,original["gap"],meta


def cohort(job,slow,batch,specs,tag,train,first=False):
    states=[[] for _ in batch]
    ids=[[] for _ in batch]
    history={a:[] for a in (*VIEWS,"long")}
    info=[]
    count=0
    for t in range(8):
        qs,loc,groups=queries(batch,specs,t)
        if not loc:
            break
        name=f"{tag}_{t}"
        if first:
            teacher=forward(job,name+"_long",qs["long"])
            g=teacher["gap"]
            answers={a:teacher["y"] for a in ARMS}
            views={a:forward(job,name+"_"+a,qs[a]) for a in VIEWS}
            answers["literal"]=views["defined"]["y"]
            record=dict(groups=groups)
        else:
            answers,views,g,record=deliver(job,name,slow,qs,groups,job.cost["counter"],not train)
        job.cost["counter"]+=1
        info.append(record)
        if train:
            history["long"].append(g)
            for a in VIEWS:
                history[a].append(views[a]["x"])
        for q,(j,k) in enumerate(loc):
            if not k:
                ids[j].append([])
                states[j].append([0]*len(ARMS))
            ids[j][-1].append(count+q)
            for i,a in enumerate(ARMS):
                states[j][-1][i]|=int(answers[a][q]==0)<<k
        count+=len(loc)
    assert all(len(out)==len(c["turns"]) for out,c in zip(states,batch,strict=True))
    job.cost["waves"][tag]=info
    if train:
        tic=stamp()
        result=slow.fit(history,ids)
        result["seconds"]=stamp()-tic
        job.cost["fitting"].append(result)
    return states


@torch.no_grad()
def main():
    packet=json.loads((stage(71)/"inputs.json").read_text())
    specs=packet["specs"]
    hist=[r for b in packet["batches"] for r in b["cases"]]
    dev=packet["dev"]
    def groups(items):
        return batches([specs[c["spec"]]["service"] for c in items])
    train=groups(hist)
    valid=groups(dev)
    assert len(hist)==5477 and len(dev)==1040
    job=Job(HERE,"YN")
    slow=Slow(job)
    job.cost.update(counter=0,waves={},fitting=[])
    logs=[]
    for t,rows in enumerate(train):
        tag=f"arrival{t}"
        out=cohort(job,slow,[hist[i] for i in rows],specs,tag,True,t==0)
        logs.extend([tag,i,h] for i,h in zip(rows,out,strict=True))
        for j in ([6,*range(6)] if t==6 else [t]):
            tag=("dev" if t==j else "last")+str(j)
            probe=valid[j]
            out=cohort(job,slow,[dev[i] for i in probe],specs,tag,False)
            logs.extend([tag,i,h] for i,h in zip(probe,out,strict=True))
        print("completed",t,len(rows),round(stamp()-job.start,2),flush=True)
    job.end(logs)


if __name__=="__main__":
    main()
