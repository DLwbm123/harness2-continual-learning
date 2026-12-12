"""Record local readings and freeze every per-prefix decision before scoring."""
import json
import time
import torch
from collections import Counter
from relation import HERE,phase,load,DOMAINS,plan,packets,replace,question,Prefix
from relation import rollout,base,WIDTH,SIDES,unpack
from engine import Native
from adapter import ExpertDelta

parse=load(phase(37)/"experiment.py","reader37").parse


def readings(model):
    handles=model.handles
    for h in handles:
        h.remove()
    rows=[]
    for d,i,k,form in plan():
        filename=HERE/f"read-{d}-{i}.json"
        if not filename.exists():
            left,right,overlap=[list(packets(d,i,k,form,s)) for s in SIDES]
            assert left[:48]==right[:48]==overlap[:48] and len(left)==len(right)==len(overlap)==96
            batch=left+right[48:]+overlap[48:]
            parse(model,d,batch)
            temp=filename.with_suffix(".tmp")
            temp.write_text(json.dumps(batch))
            temp.replace(filename)
        batch=json.loads(filename.read_text())
        assert len(batch)==192
        rows.extend(batch)
        if len(rows)%1152==0:
            print("observed",len(rows),flush=True)
    model.handles=[model.mlp.gate.register_forward_hook(model.on_router),
                   model.mlp.register_forward_hook(model.on_experts),
                   model.norm.register_forward_pre_hook(model.on_norm),
                   model.norm.register_forward_hook(model.on_output)]
    return rows


def main():
    start=time.monotonic()
    q=base()
    info=dict(size_prior=[sum(w for w,m in zip(q,WIDTH) if m==v) for v in range(1,7)])
    print("source coverage",info,flush=True)
    memory=Counter(json.loads((phase(40)/"templates.json").read_text()))
    assert len(memory)==18
    model=Native(answers=("true","false"))
    assert [model.tok.decode([i]) for i in model.options]==["true","false"]
    delta=ExpertDelta().cuda()
    delta.load_state_dict(torch.load(phase(40)/"identified-1728.pt",weights_only=True,map_location="cuda"))
    rows=readings(model)
    assert len(rows)==13824
    model.tok=Prefix(model.tok)
    counts=unmatched=0
    for i in range(0,len(rows),1536):
        block=rows[i:i+1536]
        texts=[question(r["text"],r["site"],DOMAINS[r["domain"]]) for r in block]
        _,_,before=model.collect(texts,progress=1536)
        _,_,after=model.collect(texts,delta,progress=1536)
        for r,t,x,y in zip(block,texts,before.tolist(),after.tolist(),strict=True):
            key=replace(r.pop("text"),DOMAINS[r["domain"]],True)
            n=len(model.tok.apply_chat_template([dict(role="user",content=t)],tokenize=True,add_generation_prompt=True))
            v=memory[key]
            r.update(frozen=x==0,adapter=y==0,match=bool(v),dual=v>0 if v else y==0,memory=v>0 if v else x==0)
            counts+=n
            if not v:
                unmatched+=n
        print("scoped",i+len(block),flush=True)
    (HERE/"calls.jsonl").write_text("".join(json.dumps(c)+"\n" for c in rows))
    n=0
    for side in SIDES:
        observed=unpack(rows,side)
        assert len(observed)==6912
        with (HERE/("decisions-"+side+".jsonl")).open("w") as f:
            for r in rollout(observed):
                f.write(json.dumps(r)+"\n")
                n+=1
        assert n%8640==0
        print("paired",side,n,flush=True)
    assert n==25920
    info.update(read=len(rows),bindings=n,input_pass=counts,unmatched_input=unmatched,
                read_in=sum(x["nin"] for x in rows),read_out=sum(x["nout"] for x in rows),
                seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(info))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
