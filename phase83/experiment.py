"""Free extractive proposals and online selection via a decision-position adapter."""
from plan83 import HERE,stage,TRAIN,JUDGES,ACTS,match,mentions,proposal,verify,batches
from backward import targets
import sys
import time
import json
import torch
from intervals import Job,initial_scores,Binary,Moments
sys.path.insert(0,str(stage(66)))
from writer import unhook


def extract(job,tag,items):
    from vllm import SamplingParams
    m=job.model
    opt=SamplingParams(temperature=0,max_tokens=24)
    time0=time.monotonic()
    count=generated=clipped=kept=0
    out=[]
    with unhook(m):
        for j in range(0,len(items),16):
            block=items[j:j+16]
            qs=[proposal(field,prev,now) for field,prev,now in block]
            ids=[m.tok.apply_chat_template([dict(role="user",content=q)],tokenize=True,
                    add_generation_prompt=True) for q in qs]
            assert all(0<len(row)<=744 for row in ids)
            replies=m.llm.generate([dict(prompt_token_ids=row) for row in ids],opt,use_tqdm=False)
            assert [r.prompt_token_ids for r in replies]==ids
            for (_,_,text),r in zip(block,replies,strict=True):
                choice=r.outputs[0]
                stopped=choice.finish_reason=="stop"
                clipped+=int(not stopped)
                value=match(choice.text,text) if stopped else None
                out.append(value)
                count+=len(r.prompt_token_ids)
                generated+=len(choice.token_ids)
                kept+=int(value is not None)
    job.cost["quotes"].append(dict(name=tag,n=len(items),tokens=count,generated=generated,kept=kept,
                                  clipped=clipped,seconds=time.monotonic()-time0))
    return out


def judge(job,heads,tag,qs,first):
    decisions={}
    x=None
    for a in JUDGES:
        if first and a in TRAIN:
            decisions[a]=decisions["long"]
            continue
        w=heads[a].w if a in TRAIN else None
        adapt=Binary(job,w) if w is not None else None
        q=qs[int(a=="long")]
        feats,y=job.forward(tag+"_"+a,q,adapt)
        vectors,v=initial_scores(feats,job.u)
        gap=v[:,0]-v[:,1] if w is None else (vectors@w[:,0]-.5)*10.
        assert torch.isfinite(gap).all()
        decisions[a]=(y,gap.tolist())
        if a=="short":
            x=vectors
    return x,decisions


def choose(pred,i,n,j):
    if not n:
        return [0]*len(ACTS)
    out=[j]
    for a in JUDGES:
        answers,gap=pred[a]
        idx=[h for h in range(i,i+n) if answers[h]==0]
        out.append(max(idx,key=lambda h:gap[h])-i+1 if idx else 0)
    out.append(j if j and pred["condition"][0][i+j-1]==0 else 0)
    return out


def dispatch(job,cases,specs,heads,name,feedback=None,saved=None):
    train=feedback is not None
    begin=name=="arrival0"
    bundles=[specs[c["spec"]] for c in cases]
    traces=[[[] for _ in b["fields"]] for b in bundles]
    records=[[] for _ in cases]
    features=[]
    teacher=[]
    if saved is None:
        saved={}
    for t in range(8):
        live=[i for i,c in enumerate(cases) if len(c["turns"])>t]
        if not live:
            break
        tag=f"{name}_{t}"
        items=[(f,*cases[i]["turns"][t]) for i in live for f in bundles[i]["fields"]]
        if t not in saved:
            saved[t]=extract(job,tag,items)
        offsets=iter(saved[t])
        qs=[[],[]]
        begin_at=len(teacher)
        ranges=[]
        for i in live:
            previous,current=cases[i]["turns"][t]
            spec=bundles[i]
            fields=spec["fields"]
            locs=[next(offsets) for _ in fields]
            quotes,provided=mentions(current,locs)
            start=len(qs[0])
            ranges.append((i,start,locs,provided,len(quotes)))
            for field,trace in zip(fields,traces[i],strict=True):
                row=[]
                for phrase in quotes:
                    row.append((phrase,begin_at+len(qs[0])))
                    for use in (0,1):
                        qs[use].append(verify(spec,field,previous,current,phrase,bool(use)))
                if train:
                    trace.append(row)
        assert next(offsets,"eof")=="eof"
        rec=None
        if qs[0]:
            assert len(qs[0])==len(qs[1])
            x,rec=judge(job,heads,tag,qs,begin)
            if train:
                features.append(x)
                teacher.extend(rec["long"][1])
        for i,start,locs,offers,width in ranges:
            act=[choose(rec,start+k*width,width,a) for k,a in enumerate(offers)]
            records[i].append([locs,act])
        print("dispatch",tag,len(live),len(qs[0]),round(time.monotonic()-job.start,1),flush=True)
    if train:
        # First access to feedback follows construction of every prequential choice in this cohort.
        tic=time.monotonic()
        data,info=targets(traces,feedback(),teacher)
        x=torch.cat(features)
        assert len(teacher)==len(x)
        weights={}
        for key,pairs in data.items():
            y,w=torch.tensor(pairs,device=x.device,dtype=torch.float64).unbind(1)
            assert w.sum()>0
            head=heads[key]
            head.add(x,y[:,None],w)
            head.fit(.01)
            weights[key]=float(w.sum())
        torch.cuda.synchronize()
        job.cost["updates"].append(dict(**info,weights=weights,seconds=time.monotonic()-tic,rows=len(x)))
    return records,saved


@torch.no_grad()
def main():
    d=json.loads((HERE/"inputs.json").read_text())
    specs=d["specs"]
    hist,dev=d["history"],d["dev"]
    assert len(hist)==5477 and len(dev)==1040
    assert all(set(v)=={"spec","turns"} for v in hist+dev)
    train,valid=[batches([specs[r["spec"]]["service"] for r in seq]) for seq in (hist,dev)]
    job=Job(HERE,"YN")
    heads={k:Moments(2048,1,job.u.device) for k in TRAIN}
    job.cost.update(quotes=[],updates=[],size=heads["condition"].size())
    cache={}
    rows=[]
    for t,ids in enumerate(train):
        name=f"arrival{t}"
        results,_=dispatch(job,[hist[i] for i in ids],specs,heads,name,feedback=lambda:[d["feedback"][i] for i in ids])
        rows.extend([name,i,q] for i,q in zip(ids,results,strict=True))
        for step in ([6,*range(6)] if t==6 else [t]):
            name=f"dev{t}" if t==step else f"last{step}"
            loc=valid[step]
            results,cache[step]=dispatch(job,[dev[i] for i in loc],specs,heads,name,saved=cache.get(step))
            rows.extend([name,i,q] for i,q in zip(loc,results,strict=True))
        print("group",t,len(rows),round(time.monotonic()-job.start,2),flush=True)
    job.end(rows)


if __name__=="__main__":
    main()
