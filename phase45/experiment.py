"""Fit from old operational proxies, then emit actual task decisions for the 2026 panel."""
from storage import (HERE,ops,scale,data,inputs,map_to_offset,Update,Runtime,cached,
                     ExactShared,Bounded,CAP,NAMES)
import time
import json
import torch


def load_inputs():
    assert not (HERE/"labels.json").exists()
    raw=json.loads((HERE/"inputs.json").read_text())
    assert len(raw)==len({x["id"] for x in raw})==4441
    assert raw==sorted(raw,key=lambda x:(x["date"],x["id"]))
    assert all(set(x)=={"id","date","op","text","teacher"} for x in raw)
    assert all((x["op"]=="test" and x["teacher"] is None and x["date"].startswith("2026"))
               or (x["op"] in ops.OPS and type(x["teacher"]) is bool and x["date"]<"2025") for x in raw)
    return raw


def main():
    start=time.monotonic()
    raw=load_inputs()
    model=Runtime(answers=("true","false"))
    assert [model.tok.decode([v]) for v in model.options]==["true","false"]
    model.tok=ops.Syntax(model.tok)
    def length(p):
        return len(model.tok.apply_chat_template([dict(role="user",content=p)],
                                                 tokenize=True,add_generation_prompt=True))
    def prompt(r,k):
        p=ops.QUESTIONS[k]+ops.SUFFIX+r["text"][:1400]
        while length(p)>=768:
            p=p[:-64]
        return p
    test=[x for x in raw if x["op"]=="test"]
    prompts=[prompt(x,k) for x in test for k in ops.OPS]
    rows=[dict(id=x["id"],date=x["date"],op=k) for x in test for k in ops.OPS]
    assert len(prompts)==3168
    report=dict(docs=len(test),test=len(rows),per_validation_tokens=sum(map(length,prompts)),
                train_tokens=0,stages={},full_replay_bytes=0,cap=CAP)
    policies={k:Bounded(k) for k in NAMES if k not in ("protect","replay","shared")}
    policies.update(protect=Update("protect"),replay=Update("replay"),shared=ExactShared())
    dev_cache,_,index=model.collect(prompts,progress=1536)
    ops.assign(rows,"base",(index==0).tolist())
    history=[]
    last=""
    for stage,op in enumerate(ops.OPS,1):
        block=[r for r in raw if r["op"]==op]
        assert len(block)==(1329,1391,665)[stage-1] and last<block[0]["date"]
        last=block[-1]["date"]
        teacher=torch.tensor([r["teacher"] for r in block],device="cuda")
        texts=[prompt(r,op) for r in block]
        report["train_tokens"]+=sum(map(length,texts))
        feats,_,_=model.collect(texts,progress=1024)
        if stage==1:
            scales=scale(feats)
            report["scale"]=scales
        init,rhs=data(feats,teacher,model.head)
        joint=inputs(feats,scales,"soft")
        active=feats[2].unique()
        detail=dict(n=len(block),positive=int(teacher.sum()),active=len(active),fit={})
        for arm in NAMES:
            p=policies[arm]
            print("fit",stage,arm,flush=True)
            x=inputs(feats,scales,arm) if arm in ("shared","expert") else joint
            if arm=="protect":
                info=p.learn(x,teacher,init,rhs)
            elif arm=="shared":
                info=p.learn(x,rhs)
            elif arm=="replay":
                history.append((joint,teacher,init,rhs))
                report["full_replay_bytes"]+=sum(t.numel()*t.element_size() for t in history[-1])
                batch=[torch.cat(t) for t in zip(*history)]
                info=p.learn(*batch)
                del batch
            else:
                info=p.learn(x,teacher,init,rhs,active)
            if arm!="replay":
                assert info["n"]==len(block) and info["bytes"]<=CAP
            detail["fit"][arm]=info
            adapter=map_to_offset(p.w,scales,model.head,arm)
            ops.assign(rows,arm+str(stage),cached(dev_cache,model.head,adapter))
            del x,adapter
        report["stages"][op]=detail
        del joint,feats,init,rhs,teacher
    history.clear()
    chosen=policies["soft"]
    torch.save(dict(w=chosen.w,blocks=chosen.blocks,scale=scales),HERE/"state.pt")
    contents=torch.load(HERE/"state.pt",map_location="cuda",weights_only=True)
    assert contents["scale"]==scales and len(contents["blocks"])==3
    restored=Bounded("soft")
    restored.w=contents["w"]
    restored.blocks=contents["blocks"]
    assert restored.memory_bytes()==chosen.memory_bytes()
    assert restored.unpack().size(0)==sum(len(t) for _,t in chosen.blocks)
    report["stored_file_bytes"]=(HERE/"state.pt").stat().st_size
    for arm in NAMES:
        print("native",arm,flush=True)
        w=restored.w if arm=="soft" else policies[arm].w
        adapter=map_to_offset(w,scales,model.head,arm)
        _,score,index=model.collect(prompts,adapter,progress=2048)
        assert torch.isfinite(score).all()
        ops.assign(rows,arm,(index==0).tolist())
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    report.update(peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    (HERE/"complete.json").write_text(json.dumps(report))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
