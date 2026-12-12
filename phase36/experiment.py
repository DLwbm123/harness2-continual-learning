"""Develop paired, temporally supervised decision updates on relative evidence."""
import json
from pathlib import Path
import random
import time
import math
import torch
import torch.nn.functional as F
from evidence import groups,explain
from report import metrics,paired
from adapter import ExpertDelta,logits,select
from engine import Native

HERE=Path(__file__).resolve().parent


def unpack(logs,width):
    margin = (logs[:,0]-logs[:,1]).reshape(-1,width)
    if width==1:
        return margin[:,0]
    return (margin[:,0]-margin[:,1])/2


def sentences(items,arm):
    return [q for x in items for q in ([x.raw] if arm=="raw" else [explain(x.data),explain(x.data,True)])]


def margins(feats,head,model,width):
    with torch.no_grad():
        arr=torch.cat([logits(select(feats,slice(i,i+64)),head,model)
                       for i in range(0,len(feats[0]),64)])
    return unpack(arr,width),arr


def fit(batches,cache,head,width,y):
    torch.manual_seed(350)
    rng=random.Random(350)
    adapter=ExpertDelta().cuda()
    opt=torch.optim.AdamW(adapter.parameters(),lr=.002,weight_decay=.01)
    cursor,online=0,[]
    for group in batches:
        end=cursor+len(group)
        ix=list(range(cursor,end))+rng.sample(range(cursor),min(cursor,48))
        subset=select(cache,[i*width+j for i in ix for j in range(width)])
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            pred=unpack(logits(subset,head,adapter),width)
            if step==0:
                online.append(pred[:len(group)].detach())
            loss=F.binary_cross_entropy_with_logits(pred,1-y[ix].float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(),1,error_if_nonfinite=True)
            opt.step()
        cursor=end
    assert cursor==len(y)
    return adapter,torch.cat(online)


def snapshot(cache,head,adapter,width,y):
    d,_=margins(cache,head,adapter,width)
    return summarize(d,y)


def summarize(d,y):
    return dict(n=len(y),correct=int(((d>0)==(y==0)).sum()),
                ce=float(F.binary_cross_entropy_with_logits(d,1-y.float())))


def main():
    start=time.time()
    model=Native()
    train=[g for g in groups() if g[0].domain=="ledger"]
    source=[x for g in train for x in g]
    dev=[x for g in groups() if g[0].domain=="warehouse" for x in g]
    ys=torch.tensor([x.answer for x in source],device="cuda")
    assert {x.seed for x in source}==set(range(3700,3718))
    assert {x.seed for x in dev}==set(range(3800,3809))
    rows=[dict(seed=x.seed,kind=x.kind,cycle=x.cycle,step=x.step,site=x.target,observed=x.end,
               data=x.data,answer=x.answer,vote=x.data["full"][0]-x.data["full"][1],keep=-1,always=1) for x in dev]
    diag,counts={},{}
    for arm in ("raw","relative"):
        prompts=sentences(source,arm)
        val=sentences(dev,arm)
        counts[arm]=dict(train=len(prompts),dev=len(val),
                         tokens=sum(len(model.tok.apply_chat_template([dict(role="user",content=p)],
                                  tokenize=True,add_generation_prompt=True)) for p in prompts+val))
        train_cache,_,_=model.collect(prompts,progress=512)
        test_cache,native,emitted=model.collect(val,progress=512)
        names=[arm] if arm=="raw" else ["single","pair"]
        for name in names:
            width=2 if name=="pair" else 1
            sub=slice(None,None,2) if name=="single" else slice(None)
            tx,vx=select(train_cache,sub),select(test_cache,sub)
            adapter,online=fit(train,tx,model.head,width,ys)
            frozen,raw=margins(vx,model.head,None,width)
            adapted,pred=margins(vx,model.head,adapter,width)
            assert torch.isfinite(adapted).all()
            diag[name]=dict(train_initial=snapshot(tx,model.head,None,width,ys),online=summarize(online,ys),
                            train_final=snapshot(tx,model.head,adapter,width,ys),
                            native_cache_matches=int((emitted[sub]==raw.argmax(1)).sum()),
                            native_n=len(raw),active=len(tx[2].unique()))
            for r,old,new in zip(rows,frozen.tolist(),adapted.tolist()):
                r[name+"_base"],r[name]=old,new
            if name=="pair":
                torch.save(adapter.state_dict(),HERE/"delta.pt")
                loaded=ExpertDelta().cuda()
                loaded.load_state_dict(torch.load(HERE/"delta.pt",weights_only=True))
                _,live,emitted2=model.collect(val,loaded,progress=512)
                d=unpack(live,2)
                diag[name].update(live_cache_matches=int((emitted2==pred.argmax(1)).sum()),
                                  joint_matches=int(((d>0)==(adapted>0)).sum()),joint_n=len(dev),
                                  mean_abs_error=float((d-adapted).abs().mean()),
                                  max_abs_error=float((d-adapted).abs().max()))
                for r,value in zip(rows,d.tolist()):
                    r["live"]=value
    arms=["keep","always","vote","raw_base","raw","single_base","single","pair_base","pair","live"]
    report=dict(training=diag,cost=counts,by_condition={},peak=torch.cuda.max_memory_allocated())
    for kind in ("overall","stable","regroup","random"):
        rr=[r for r in rows if kind=="overall" or r["kind"]==kind]
        report["by_condition"][kind]={a:metrics(rr,a) for a in arms}
    report["pair_raw"]=paired(rows,"pair","raw")
    report["pair_vote"]=paired(rows,"pair","vote")
    v=report["by_condition"]["overall"]
    report["passed"]=report["pair_raw"][1]>0 and v["pair"]["ce"]<v["raw"]["ce"]
    report["seconds"]=time.time()-start
    export=HERE/"export"
    export.mkdir(exist_ok=True)
    (export/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    (export/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (HERE/"complete.json").write_text(json.dumps(dict(source=len(source),dev=len(dev),passed=report["passed"])))
    print(json.dumps(v),flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
