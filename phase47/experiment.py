"""Learn operators sequentially. Release the same-content probes after updating the router."""
import time
import json
import torch
from prompts import OPS,PARAPHRASE,test_plan
from selection import (HERE,phase,Runtime,ops,choose_words,learn,scale,cached,Bank,CONTROLS,
                       LEARNED,FIXED,map_to_offset,CAP)


def main():
    start=time.monotonic()
    assert not (HERE/"labels.json").exists() and OPS==ops.OPS
    raw=json.loads((HERE/"inputs.json").read_text())
    assert len(raw)==len({r["id"] for r in raw})==4118
    assert raw==sorted(raw,key=lambda r:(r["date"],r["id"]))
    assert all(set(x)=={"id","date","op","text","teacher"} for x in raw)
    assert all((x["op"]=="test" and x["teacher"] is None and x["date"].startswith("2025"))
               or (x["op"] in OPS and type(x["teacher"]) is bool and x["date"]<"2025") for x in raw)
    model=Runtime(answers=("true","false"))
    assert [model.tok.decode([v]) for v in model.options]==["true","false"]
    model.tok=ops.Syntax(model.tok)
    def length(p):
        return len(model.tok.apply_chat_template([dict(role="user",content=p)],
                                                 tokenize=True,add_generation_prompt=True))
    def prompt(r,q):
        p=q+ops.SUFFIX+r["text"][:1400]
        while length(p)>=768:
            p=p[:-64]
        return p
    test=[r for r in raw if r["op"]=="test"]
    rows=[]
    queries=[]
    lexical=[]
    known=[]
    for r,k,style,form in test_plan(test):
        q=ops.QUESTIONS[k] if form<0 else PARAPHRASE[k][form]
        queries.append(prompt(r,q))
        rows.append(dict(id=r["id"],date=r["date"],op=k,style=style,form=form))
        lexical.append(choose_words(q))
        known.append(OPS.index(k))
    assert len(queries)==4398
    info=dict(docs=len(test),test=len(rows),per_validation_tokens=sum(map(length,queries)),
              train_tokens=0,additional_tokens=0,extra_calls=0,stages={},cap=CAP)
    dev,_,index=model.collect(queries,progress=2048)
    ops.assign(rows,"base",(index==0).tolist())
    banks={}
    end=""
    for stage,op in enumerate(OPS,1):
        block=[r for r in raw if r["op"]==op]
        assert len(block)==(1329,1391,665)[stage-1] and end<block[0]["date"]
        end=block[-1]["date"]
        target=torch.tensor([x["teacher"] for x in block],device="cuda")
        canonical=[prompt(r,ops.QUESTIONS[op]) for r in block]
        info["train_tokens"]+=sum(map(length,canonical))
        feats,_,_=model.collect(canonical,progress=1024)
        if stage==1:
            scales=scale(feats)
            info["scale"]=scales
        paired=[]
        for k in OPS[:stage-1]:
            probes=[prompt(r,ops.QUESTIONS[k]) for r in block]
            earlier,_,_=model.collect(probes,progress=1024)
            paired.append(earlier)
            info["additional_tokens"]+=sum(map(length,probes))
            info["extra_calls"]+=len(probes)
            del earlier
        print("learn",op,len(block),len(paired),flush=True)
        detail=learn(banks,feats,paired,scales,target,model.head)
        del feats,paired,target
        info["stages"][op]=detail
        for arm in LEARNED:
            local=Bank(banks[arm],model.head)
            flags=cached(dev,model.head,local)
            ops.assign(rows,arm+str(stage),flags)
            for r,choice in zip(rows,local.trace,strict=True):
                r[arm+str(stage)+"_choice"]=choice
            del local
    assert info["extra_calls"]==2721
    torch.save(banks["pair"],HERE/"state.pt")
    banks["pair"]=torch.load(HERE/"state.pt",weights_only=True,map_location="cuda")
    info["stored_file_bytes"]=(HERE/"state.pt").stat().st_size
    assert info["stored_file_bytes"]<=CAP
    for arm in CONTROLS+LEARNED+FIXED:
        print("native",arm,flush=True)
        if arm in CONTROLS:
            past=torch.load(phase(43 if arm=="protect" else 45)/"state.pt",map_location="cuda",weights_only=True)
            assert max(abs(a-b) for a,b in zip(past["scale"],scales))<1.e-3
            adapter=map_to_offset(past["w"],past["scale"],model.head,arm)
            del past
        elif arm in LEARNED:
            adapter=Bank(banks[arm],model.head)
        else:
            assigned=torch.tensor(lexical if arm=="lexical" else known,device="cuda")
            adapter=Bank(banks["pair"],model.head,forced=assigned)
        _,y,index=model.collect(queries,adapter,progress=2048)
        assert torch.isfinite(y).all()
        ops.assign(rows,arm,(index==0).tolist())
        if arm in LEARNED+FIXED:
            for r,choice in zip(rows,adapter.trace,strict=True):
                r[arm+"_choice"]=choice
            if arm in FIXED:
                assert adapter.trace==(lexical if arm=="lexical" else known)
        del adapter
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    info.update(peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    (HERE/"complete.json").write_text(json.dumps(info))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
