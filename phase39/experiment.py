"""Write all predictions without accessing evaluation outcomes."""
import json
import random
import time
from collections import Counter
from corpus import groups,HERE,Prefix
from fit import solve,scores,Residual
from adapter import ExpertDelta,select,logits
from engine import Native
import torch
import torch.nn.functional as F


def put(rows,arm,values):
    assert len(values)==len(rows)
    for r,v in zip(rows,values):
        r[arm]=bool(v)


def run():
    start=time.time()
    model=Native(answers=("true","false"))
    model.tok=Prefix(model.tok)
    train=[g for i in range(18) for g in groups(i)]
    valid=[r for i in range(30,66) for g in groups(i) for r in g]
    assert all("identified" not in r and "truth" not in r for r in valid)
    identified=[r for g in train for r in g if r["identified"] is not None]
    source=[r[k] for r in identified for k in ("prompt","twin")]
    test=[r["prompt"] for r in valid]
    source_cache,_,_=model.collect(source,progress=1024)
    dev_cache,_,frozen=model.collect(test,progress=1024)
    lengths=lambda p:len(model.tok.apply_chat_template([dict(role="user",content=p)],
                                                       tokenize=True,add_generation_prompt=True))
    cost={"visits":sum(len(g) for g in train),"supervised":len(identified),"test":len(test),
          "source_tokens":sum(map(lengths,source[::2])),"extra_alias_tokens":sum(map(lengths,source[1::2])),
          "per_validation_tokens":sum(map(lengths,test)),"segments":{}}
    export=[{k:r[k] for k in ("index","form","cycle","site")} for r in valid]
    put(export,"base",(frozen==0).tolist())
    rng=random.Random(380)
    torch.manual_seed(380)
    adam=ExpertDelta().cuda()
    opt=torch.optim.AdamW(adam.parameters(),lr=.001,weight_decay=.01)
    labels=torch.tensor([r["identified"] for r in identified],device="cuda")
    memory=Counter()
    used=0
    assert len(train)==288 and len(test)==3456
    for j,g in enumerate(train,1):
        fresh=[r for r in g if r["identified"] is not None]
        if fresh:
            for row in fresh:
                memory[row["key"]]+=1 if row["identified"] else -1
            k=used+len(fresh)
            ix=list(range(used,k))+rng.sample(range(used),min(used,48))
            block=select(source_cache,[2*i for i in ix])
            y=(~labels[ix]).long()
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(logits(block,model.head,adam),y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adam.parameters(),1,error_if_nonfinite=True)
                opt.step()
            used=k
        if j%96:
            continue
        segment=j//96
        print("fit before evaluation",segment,used,flush=True)
        diag={}
        for arm in ["single","shared","paired"]:
            stride=2 if arm=="single" else 1
            feats=select(source_cache,slice(0,2*used,stride))
            y=labels[:used] if stride==2 else labels[:used].repeat_interleave(2)
            then=time.monotonic()
            param,info=solve(feats,model.head,y,pooled=(arm=="shared"))
            torch.cuda.synchronize()
            info["solver_seconds"]=time.monotonic()-then
            diag[arm]=info
            put(export,arm+str(segment),scores(dev_cache,model.head,param))
            if arm=="paired":
                final=param
        cost["segments"][segment]=diag
        put(export,"adam"+str(segment),scores(dev_cache,model.head,adam))
        matched=[memory[r["key"]] for r in valid]
        put(export,"dictionary"+str(segment),[v>0 if v else rec["base"] for v,rec in zip(matched,export)])
        put(export,"matched"+str(segment),[v!=0 for v in matched])
    assert used==len(identified)
    torch.save(final.state_dict(),HERE/"delta.pt")
    loaded=Residual(**torch.load(HERE/"delta.pt",map_location="cuda",weights_only=True))
    for name,adapter in [("live",loaded),("adam_live",adam)]:
        print("native",name,flush=True)
        _,scores_live,pred=model.collect(test,adapter,progress=1024)
        assert torch.isfinite(scores_live).all()
        put(export,name,(pred==0).tolist())
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in export))
    cost.update(seconds=time.time()-start,peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(cost))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    run()
