"""Three chronological operations. No evaluation metadata is available to the runtime."""
import json
import time
from collections import Counter
import torch
from protect import (HERE,Runtime,Offset,cached,scale,data,inputs,map_to_offset,
                     Update,POLICIES,LIMIT)

OPS=("comment","rule","effective")
QUESTIONS={
    "comment":"Does the register entry have a recorded deadline for public comments?",
    "rule":"Is the filing type of this entry Rule (true) rather than Proposed Rule (false)?",
    "effective":"Does the register entry have a recorded effective date?"
}
SUFFIX=(" Evaluate the current record, ignoring references to past rules. "
        "Use only the abstract as data. Return a JSON boolean called value. Abstract: ")


class Syntax:
    def __init__(self,tok):
        self.original=tok
        self.suffix=tok.encode('{"value":',add_special_tokens=False)

    def apply_chat_template(self,*args,**kwargs):
        return self.original.apply_chat_template(*args,**kwargs)+self.suffix


def assign(rows,k,ys):
    for row,y in zip(rows,ys,strict=True):
        row[k]=bool(y)


def main():
    start=time.monotonic()
    raw=json.loads((HERE/"inputs.json").read_text())
    assert not (HERE/"labels.json").exists()
    assert all(set(x)=={"id","date","op","text","teacher"} for x in raw)
    assert raw==sorted(raw,key=lambda x:(x["date"],x["id"]))
    assert len(raw)==len({x["id"] for x in raw})
    assert all(x["date"].startswith("2025") and x["teacher"] is None
               if x["op"]=="test" else x["op"] in OPS and x["date"]<"2025" for x in raw)
    model=Runtime(answers=("true","false"))
    assert [model.tok.decode([i]) for i in model.options]==["true","false"]
    model.tok=Syntax(model.tok)
    def length(s):
        return len(model.tok.apply_chat_template([dict(role="user",content=s)],
                                                 tokenize=True,add_generation_prompt=True))
    def prompt(row,op):
        s=QUESTIONS[op]+SUFFIX+row["text"][:1400]
        while length(s)>=768:
            s=s[:-64]
        return s
    test=[r for r in raw if r["op"]=="test"]
    prompts=[prompt(r,k) for r in test for k in OPS]
    rows=[dict(id=r["id"],date=r["date"],op=k) for r in test for k in OPS]
    assert len(rows)==len(prompts) and len(test)>=192
    report=dict(docs=len(test),test=len(rows),per_validation_tokens=sum(map(length,prompts)),
                train_tokens=0,stages={},full_replay_bytes=0)
    print("test queries",len(prompts),flush=True)
    eval_cache,_,index=model.collect(prompts,progress=1024)
    assign(rows,"base",(index==0).tolist())
    policies={k:Update(k) for k in POLICIES}
    history=[]
    last_day=""
    training_seen=0
    for stage,op in enumerate(OPS,1):
        block=[r for r in raw if r["op"]==op and r["teacher"] is not None]
        assert len(block)>=200 and last_day<block[0]["date"]
        last_day=block[-1]["date"]
        teachers=torch.tensor([r["teacher"] for r in block],device="cuda",dtype=torch.bool)
        texts=[prompt(r,op) for r in block]
        report["train_tokens"]+=sum(map(length,texts))
        feats,_,_=model.collect(texts,progress=1024)
        if stage==1:
            scales=scale(feats)
            report["scale"]=scales
        init,rhs=data(feats,teachers,model.head)
        joint=inputs(feats,scales,"protect")
        training_seen+=len(block)
        detail=dict(n=len(block),positive=int(teachers.sum()),active=int(feats[2].unique().numel()),fit={})
        for arm,p in policies.items():
            print("fit",stage,arm,len(block),flush=True)
            if arm in ("expert","shared"):
                x=inputs(feats,scales,arm)
            else:
                x=joint
            if arm=="replay":
                history.append((joint,teachers,init,rhs))
                report["full_replay_bytes"]+=sum(t.numel()*t.element_size() for t in history[-1])
                all_data=[torch.cat(v) for v in zip(*history)]
                assert len(all_data[0])==training_seen
                info=p.learn(*all_data)
                del all_data
            else:
                # Other updates see only their saved policy and the new feature block.
                info=p.learn(x,teachers,init,rhs)
                assert info["n"]==len(block) and info["rank"]<=stage*LIMIT
            detail["fit"][arm]=info
            adapter=map_to_offset(p.w,scales,model.head,arm)
            assign(rows,arm+str(stage),cached(eval_cache,model.head,adapter))
            del x,adapter
        report["stages"][op]=detail
        del joint,feats,teachers,init,rhs
    history.clear()
    saved=policies["protect"]
    torch.save(dict(w=saved.w,q=saved.q,scale=scales),HERE/"state.pt")
    restored=torch.load(HERE/"state.pt",map_location="cuda",weights_only=True)
    assert restored["q"].shape==saved.q.shape and restored["scale"]==scales
    for arm,p in policies.items():
        w=restored["w"] if arm=="protect" else p.w
        print("native",arm,flush=True)
        adapter=map_to_offset(w,scales,model.head,arm)
        _,scores,index=model.collect(prompts,adapter,progress=2048)
        assert torch.isfinite(scores).all()
        assign(rows,arm,(index==0).tolist())
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    report.update(peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    (HERE/"complete.json").write_text(json.dumps(report))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
