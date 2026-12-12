"""Deliver the whole cohort before learning. Only the privileged comparator reads past request annotations."""
from spec78 import HERE,stage,TRAIN,DEPLOY,ARMS,batches,prompt,ask,random
from clocks import Job,Write,Binary,initial_scores,timeline
import torch
import json
import time


def active(cases,specs,t):
    for j,c in enumerate(cases):
        if t<len(c["turns"]):
            b=specs[c["spec"]]
            previous,current=c["turns"][t]
            for k,field in enumerate(b["fields"]):
                yield j,k,b,field,previous,current


def layout(items):
    ls,ss=[],[]
    for i,k,b,field,prev,now in items:
        ls.append(prompt(b,field,prev,now,True))
        ss.append(prompt(b,field,prev,now,False))
    return ls,ss


def encode(job,name,qs,head=None):
    h,y=job.forward(name,qs,head)
    x,v=initial_scores(h,job.u)
    return x,v[:,0]-v[:,1],y


def restore(job,ls,name,p,gap,rng):
    n=len(ls)
    m=n//5
    low=sorted(range(n),key=lambda i:gap[i])[:m]
    selected={}
    for a,ids in (("restore",low),("random",rng.sample(range(n),m))):
        ids=sorted(ids)
        y=p["pooled"].copy()
        if ids:
            _,_,z=encode(job,name+"_"+a,[ls[i] for i in ids])
            for i,v in zip(ids,z,strict=True):
                y[i]=v
        p[a]=y
        selected[a]=ids
    selected["gap"]=gap
    return selected


def dispatch(job,open_model,priv,cases,specs,name,rng,first,train):
    assert all(set(c)=={"turns","spec"} and 0<len(c["turns"])<=8 for c in cases)
    outputs=[[] for c in cases]
    seen=[[] for c in cases]
    xx,gg=[],[]
    chosen=[]
    off=0
    for turn in range(8):
        loc=list(active(cases,specs,turn))
        if not loc:
            break
        tag=f"{name}_{turn}"
        ls,ss=layout(loc)
        _,g,long=encode(job,tag+"_long",ls)
        x,_,short=encode(job,tag+"_short",ss)
        if train:
            xx.append(x)
            gg.append(g)
        p=dict(long=long,short=short)
        if first:
            p.update({a:long for a in ARMS[2:]})
            selection={}
        else:
            for a in DEPLOY[2:]:
                w=(priv if a=="early" else open_model).fit[a].w
                z,_,y=encode(job,tag+"_"+a,ss,Binary(job,w))
                if a=="pooled":
                    gap=(z@w[:,0]-.5).abs().tolist()
                p[a]=y
            selection=restore(job,ls,tag,p,gap,rng)
        chosen.append(selection)
        for i,(j,k,*_) in enumerate(loc):
            if k==0:
                outputs[j].append([0]*len(ARMS))
                seen[j].append([])
            seen[j][-1].append(off+i)
            for a,arm in enumerate(ARMS):
                outputs[j][-1][a]|=int(p[arm][i]==0)<<k
        off+=len(loc)
    assert all(len(c["turns"])==len(h) for c,h in zip(cases,outputs,strict=True))
    if train:
        return outputs,chosen,(torch.cat(xx),torch.cat(gg),*timeline(seen,job.u.device))
    return outputs,chosen,None


def learn(job,open_model,priv,cases,specs,history,reference,t):
    # Extra teacher prompt runs AFTER current decisions. No subsequent user reply is included.
    x,given,ix,mask=history
    follow=[ask(b,field,previous) for turn in range(1,8)
            for j,k,b,field,previous,current in active(cases,specs,turn)]
    asked=given.new_zeros(len(given))
    if follow:
        _,r,_=encode(job,f"teacher_{t}",follow)
        asked[-len(follow):]=r
    assert len(given)==len(follow)+len(ix)
    tic=time.monotonic()
    estimates,weights=open_model.commit(x,ix,mask,given,asked)
    weights.update(priv.privileged(x,ix,mask,reference))
    torch.cuda.synchronize()
    return estimates,dict(seconds=time.monotonic()-tic,weights=weights,fields=len(ix),
                          slots=len(given),follows=len(follow))


@torch.no_grad()
def main():
    d=json.loads((stage(71)/"inputs.json").read_text())
    catalog=d["specs"]
    hist=[c for b in d["batches"] for c in b["cases"]]
    dev=d["dev"]
    annotation=[v for b in d["batches"] for v in b["receipts"]]
    def keys(rows):
        return [catalog[c["spec"]]["service"] for c in rows]
    assert set(keys(hist))==set(keys(dev)) and len(hist)==5477 and len(dev)==1040
    train=batches(keys(hist))
    valid=batches(keys(dev))
    job=Job(HERE,"YN")
    learner,priv=Write(job,TRAIN),Write(job,("early",))
    rng=random.Random(781)
    job.cost.update(stages=[],selection={},bytes_per_method=learner.fit["pooled"].size())
    log=[]
    for t,(current,check) in enumerate(zip(train,valid,strict=True)):
        part=[hist[i] for i in current]
        name=f"arrival{t}"
        z,selected,store=dispatch(job,learner,priv,part,catalog,name,rng,t==0,True)
        job.cost["selection"][name]=selected
        predicted,info=learn(job,learner,priv,part,catalog,store,[annotation[i] for i in current],t)
        del store
        job.cost["stages"].append(info)
        start=0
        for i,r in zip(current,z,strict=True):
            width=len(catalog[hist[i]["spec"]]["fields"])
            log.append([name,i,r,predicted[start:start+width]])
            start+=width
        assert start==len(predicted)
        for k in ([6,*range(6)] if t==6 else [t]):
            name=f"dev{k}" if k==t else f"last{k}"
            subset=[dev[i] for i in valid[k]]
            z,selected,_=dispatch(job,learner,priv,subset,catalog,name,rng,False,False)
            job.cost["selection"][name]=selected
            log.extend([name,i,r] for i,r in zip(valid[k],z,strict=True))
        print("cohort complete",t,len(current),len(check),flush=True)
    job.end(log)


if __name__=="__main__":
    main()
