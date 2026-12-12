"""Request one registered operation and run its learned residual on new document groups."""
import time
import json
import torch
from questions import ASK,OPS,requests
from operators import BLOCKS,fit,norm,scores
from contextual import (SpanRuntime,Installed,prepare,HERE,ops,phase,Bank,data,
                        map_to_offset,tensor_bytes,CAP)


def select_tool(model,prompts):
    from vllm import SamplingParams
    options=model.options
    params=model.params
    codes=[model.tok.encode(a,add_special_tokens=False) for a in "ABC"]
    assert all(len(t)==1 for t in codes)
    try:
        model.options=[t[0] for t in codes]
        model.params=SamplingParams(temperature=0,max_tokens=1,allowed_token_ids=model.options)
        _,_,choice=model.collect(prompts,progress=512)
        return choice.tolist()
    finally:
        model.options=options
        model.params=params


def menu(q,tools):
    lines=[f"{a}. {ops.QUESTIONS[op]}" for a,op in zip("ABC",tools,strict=True)]
    return ("Choose the registered operation that answers the user's question for every item in a batch. "
            "The system will count the positive answers. Return only A, B or C.\n"+
            "\n".join(lines)+"\nQuestion for each document: "+q+"\nOperation:")


def read():
    assert not (HERE/"labels.json").exists() and OPS==ops.OPS
    source=json.loads((HERE/"source.json").read_text())
    docs=json.loads((HERE/"inputs.json").read_text())
    assert len(source)==3385 and len(docs)==1664
    assert len(source)+len(docs)==len({r["id"] for r in source+docs})
    assert all(set(x)=={"id","date","op","teacher","text"} and x["op"] in OPS
               and x["date"]<"2025" and type(x["teacher"]) is bool for x in source)
    assert all(set(x)=={"id","date","text","batch"} and "2025"<=x["date"]<"2026-12" for x in docs)
    assert source+docs==sorted(source+docs,key=lambda x:(x["date"],x["id"]))
    return source,docs


def learn(model,source,meta):
    weights={a:[] for a in BLOCKS}
    end=""
    for j,k in enumerate(OPS):
        current=[r for r in source if r["op"]==k]
        assert len(current)==(1329,1391,665)[j] and end<current[0]["date"]
        end=current[-1]["date"]
        texts,windows=zip(*(prepare(model.tok,r,k) for r in current))
        meta["train_input"]+=sum(w[2] for w in windows)
        meta["train_abstract"]+=sum(w[1]-w[0] for w in windows)
        print("observe",k,len(current),flush=True)
        model.windows_for(windows,True)
        feats,_,_=model.collect(texts,progress=1024)
        blocks=model.take()
        blocks["h"]=feats[0].float()+feats[1].float()
        if j==0:
            scales={name:norm(mat) for name,mat in blocks.items()}
            assert min(scales.values())>0
            meta["scales"]=scales
        targets=torch.tensor([r["teacher"] for r in current],device="cuda")
        init,rhs=data(feats,targets,model.head)
        detail=dict(n=len(current),positive=int(targets.sum()),document_experts=len(model.coverage),
                    last_token_experts=len(feats[2].unique()),fits={})
        for a in BLOCKS:
            print("fit",k,a,flush=True)
            w=fit(blocks,scales,a,rhs)
            weights[a].append(w)
            before=init+scores(blocks,w)
            size=tensor_bytes(weights[a])
            assert size<=CAP
            detail["fits"][a]=dict(bytes=size,fit=int(((before>0)==targets).sum()))
            del w,before
        meta["stages"][k]=detail
        del blocks,feats,init,rhs,targets,texts,windows
    path=HERE/"state.pt"
    torch.save(weights["active"],path)
    del weights["active"]
    weights["active"]=torch.load(path,weights_only=True,map_location="cuda")
    meta["file_bytes"]=path.stat().st_size
    assert meta["file_bytes"]<=CAP
    return weights


@torch.no_grad()
def main():
    start=time.monotonic()
    source,docs=read()
    plan=list(requests(docs))
    model=SpanRuntime(answers=("true","false"))
    assert [model.tok.decode([i]) for i in model.options]==["true","false"]
    meta=dict(documents=len(docs),requests=len(plan),train=len(source),train_input=0,
              train_abstract=0,stages={},cap=CAP,seconds_by_arm={})
    model.tok=ops.Syntax(model.tok)
    weights=learn(model,source,meta)
    del source
    meta["training_seconds"]=time.monotonic()-start
    model.tok=model.tok.original
    routes=[menu(ASK[k][f],order) for _,_,k,f,order in plan]
    meta["route_input"]=sum(len(model.tok.apply_chat_template([dict(role="user",content=q)],
                          tokenize=True,add_generation_prompt=True)) for q in routes)
    chosen=select_tool(model,routes)
    model.tok=ops.Syntax(model.tok)
    rows=[]
    for (batch,group,k,f,order),code in zip(plan,chosen,strict=True):
        rows.append(dict(batch=batch,ids=[d["id"] for d in group],month=group[0]["date"][:7],
                         op=k,form=f,order=order,choice=order[code],values={}))
    # Cache all three fixed tool outputs for common controls and privileged routing.
    key=[(r["id"],k) for r in docs for k in OPS]
    fixed,windows=zip(*(prepare(model.tok,r,k) for r in docs for k in OPS))
    ids=torch.tensor([OPS.index(k) for _,k in key],device="cuda")
    meta["per_pass"]=len(key)
    meta["per_pass_input"]=sum(t[2] for t in windows)
    meta["per_pass_abstract"]=sum(t[1]-t[0] for t in windows)
    meta["selected_document_pairs"]=len({(i,r["choice"]) for r in rows for i in r["ids"]})
    assert len(fixed)==len(rows)*4==4992 and len(rows)==1248
    for arm in ("frozen","soft","answer",*BLOCKS):
        print("native",arm,flush=True)
        head=time.monotonic()
        if arm=="frozen":
            adapter=None
        elif arm=="answer":
            checkpoint=torch.load(phase(47)/"state.pt",weights_only=True,map_location="cuda")
            adapter=Bank(checkpoint,model.head,forced=ids)
            del checkpoint
        elif arm=="soft":
            past=torch.load(phase(45)/"state.pt",weights_only=True,map_location="cuda")
            adapter=map_to_offset(past["w"],past["scale"],model.head,"soft")
            del past
        else:
            adapter=Installed(arm,weights[arm],model.head,ids)
            if arm!="shared":
                model.windows_for(windows,False)
        feats,y,index=model.collect(fixed,adapter,progress=1536)
        assert torch.isfinite(y).all() and len(index)==len(key)
        if arm=="answer":
            assert adapter.trace==ids.tolist()
        if arm in BLOCKS:
            assert adapter.used==len(key) and adapter.aux is None
            if arm!="shared":
                assert model.take() is None
        cache=dict(zip(key,(index==0).tolist(),strict=True))
        for r in rows:
            r["values"][arm]=[cache[i,r["choice"]] for i in r["ids"]]
            if arm=="active":
                r["values"]["known"]=[cache[i,r["op"]] for i in r["ids"]]
        meta["seconds_by_arm"][arm]=time.monotonic()-head
        del adapter,feats,y,index
    for r in rows:
        assert len(r["values"])==9
        r["delivered"]={a:sum(v) for a,v in r["values"].items()}
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    meta.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                outputs=meta["train"]+len(plan)+len(meta["seconds_by_arm"])*len(key))
    (HERE/"complete.json").write_text(json.dumps(meta))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
