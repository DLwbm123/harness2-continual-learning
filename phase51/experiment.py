"""One real generated function call, one execution, one independent generated delivery."""
from pathlib import Path
import json
import time
import sys
import torch
from questions import OPS,requests,messages,tools,parse,delivery

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase50" if (ROOT/"phase50").exists() else "trial50")))
from contextual import SpanRuntime,Installed,prepare,ops,phase,Bank,data,map_to_offset
from selection import inputs,scale,ridge


def restore_shared(model,source,meta):
    result=[]
    end=""
    for k,n in zip(OPS,(1329,1391,665),strict=True):
        group=[r for r in source if r["op"]==k]
        assert len(group)==n and end<group[0]["date"]
        end=group[-1]["date"]
        texts,windows=zip(*(prepare(model.tok,r,k) for r in group))
        feats,_,_=model.collect(texts,progress=1024)
        meta["shared_tokens"]+=sum(t[-1] for t in windows)
        if not result:
            scales=scale(feats)
        teacher=torch.tensor([r["teacher"] for r in group],device="cuda")
        _,rhs=data(feats,teacher,model.head)
        w=ridge(inputs(feats,scales,"shared"),rhs)
        result.append(dict(h=w/scales[0]))
        del feats,teacher,rhs
    assert meta["shared_tokens"]==614882
    return result


def prepare_tools(model,docs,shared,meta):
    # Values depend only on document and fixed operation. The dispatcher sees no labels.
    keys=[(r["id"],k) for r in docs for k in OPS]
    texts,windows=zip(*(prepare(model.tok,r,k) for r in docs for k in OPS))
    which=torch.tensor([OPS.index(k) for _,k in keys],device="cuda")
    meta["tool_inputs_per_pass"]=sum(w[-1] for w in windows)
    cache={}
    for arm in ("frozen","installed","shared","active","soft"):
        print("prepare",arm,len(texts),flush=True)
        if arm=="frozen":
            adapter=None
        elif arm=="soft":
            past=torch.load(phase(45)/"state.pt",weights_only=True,map_location="cuda")
            adapter=map_to_offset(past["w"],past["scale"],model.head,"soft")
            del past
        elif arm=="installed":
            bank=torch.load(phase(47)/"state.pt",weights_only=True,map_location="cuda")
            adapter=Bank(bank,model.head,forced=which)
            del bank
        else:
            weights=shared if arm=="shared" else torch.load(phase(50)/"state.pt",weights_only=True,map_location="cuda")
            adapter=Installed(arm,weights,model.head,which)
            if arm=="active":
                model.windows_for(windows,False)
        feats,logits,index=model.collect(texts,adapter,progress=1536)
        assert torch.isfinite(logits).all()
        if arm=="installed":
            assert adapter.trace==which.tolist()
        if arm=="active":
            assert model.take() is None
        if arm in ("active","shared"):
            assert adapter.used==len(texts) and adapter.aux is None
        cache[arm]=dict(zip(keys,(index==0).tolist(),strict=True))
        del feats,logits,index,adapter
    return cache


def prompt(tok,r,answer=None):
    m=messages(r)
    if answer is not None:
        m.extend([dict(role="assistant",content=r["call"]),
                  dict(role="tool",content=json.dumps(answer))])
    return tok.apply_chat_template(m,tools=tools(r,ops.QUESTIONS),tokenize=True,add_generation_prompt=True)


def free(model,queue,limit,tally):
    from vllm import SamplingParams
    params=SamplingParams(temperature=0,max_tokens=limit)
    assert not params.allowed_token_ids
    for start in range(0,len(queue),16):
        group=queue[start:start+16]
        assert all(len(v)+limit<=768 for v in group)
        out=model.llm.generate([dict(prompt_token_ids=v) for v in group],params,use_tqdm=False)
        assert [v.prompt_token_ids for v in out]==group
        for item,ids in zip(out,group,strict=True):
            piece=item.outputs[0]
            tokens=list(piece.token_ids)
            tally["requests"]+=1
            tally["tokens_in"]+=len(ids)
            tally["tokens_out"]+=len(tokens)
            tally["limit_hits"]+=int(piece.finish_reason=="length")
            if tokens and tokens[-1]==model.tok.eos_token_id:
                tokens.pop()
            yield model.tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if start%384==0:
            print("generated",limit,start+len(group),"/",len(queue),flush=True)


def tally():
    return dict(requests=0,tokens_in=0,tokens_out=0,limit_hits=0)


def main():
    start=time.monotonic()
    assert not (HERE/"labels.json").exists() and OPS==ops.OPS
    docs=json.loads((HERE/"inputs.json").read_text())
    source=json.loads((HERE/"source.json").read_text())
    assert len(source)==3385 and len(docs)>=300 and len(docs)%4==0
    assert len({x["id"] for x in docs+source})==len(docs)+len(source)
    assert all(set(x)=={"id","date","text","batch"} and "2025"<=x["date"]<"2026-12" for x in docs)
    assert all(set(x)=={"id","date","text","op","teacher"} and x["date"]<"2025"
               and type(x["teacher"]) is bool for x in source)
    assert source+docs==sorted(source+docs,key=lambda x:(x["date"],x["id"]))
    rows=list(requests(docs))
    meta=dict(documents=len(docs),shared_tokens=0,rows=len(rows),first=tally(),second=tally(),
              model_tool_evaluations=5*len(docs)*3)
    model=SpanRuntime(answers=("true","false"))
    assert [model.tok.decode([i]) for i in model.options]==["true","false"]
    model.tok=ops.Syntax(model.tok)
    shared=restore_shared(model,source,meta)
    del source
    cache=prepare_tools(model,docs,shared,meta)
    del docs,shared
    model.tok=model.tok.original
    for hook in model.handles:
        hook.remove()
    model.handles=[]
    model.returned.clear()
    meta["preparation_seconds"]=time.monotonic()-start
    # The two free generations use the base model with no hooks or token mask.
    hints=[prompt(model.tok,r) for r in rows]
    for r,call in zip(rows,free(model,hints,80,meta["first"]),strict=True):
        r["call"]=call
        r["choice"]=parse(r,call)
    del hints
    pending=[]
    queue=[]
    for r in rows:
        r["runs"]={}
        for arm,registry in cache.items():
            if arm=="soft" and r["stage"]!=3:
                continue
            part=r["runs"][arm]=dict(values=None,reply=None,number=None)
            if r["choice"] is None:
                continue
            assert r["choice"] in OPS[:r["stage"]]
            flags=[registry[i,r["choice"]] for i in r["ids"]]
            part["values"]=flags
            pending.append(part)
            queue.append(prompt(model.tok,r,flags))
    assert meta["first"]["requests"]==len(rows)
    print("valid tools",sum(r["choice"] is not None for r in rows),flush=True)
    for part,response in zip(pending,free(model,queue,24,meta["second"]),strict=True):
        part["reply"]=response
        part["number"]=delivery(response)
    assert meta["second"]["requests"]==len(pending)
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    meta.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(meta))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
