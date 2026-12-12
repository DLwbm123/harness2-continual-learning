"""A local model selects one installed action, then a fixed tool executes it for the batch."""
from pathlib import Path
import sys
import time
import json
import torch
from questions import ASK,OPS,requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase47" if (ROOT/"phase47").exists() else "trial47")))
from selection import Runtime,ops,Bank,phase,map_to_offset,choose_words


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


def main():
    start=time.monotonic()
    assert not (HERE/"labels.json").exists() and OPS==ops.OPS
    raw=json.loads((HERE/"inputs.json").read_text())
    assert len(raw)>=400 and len(raw)==len({r["id"] for r in raw})
    assert all(set(x)=={"id","date","text","batch"} for x in raw)
    assert raw==sorted(raw,key=lambda x:(x["date"],x["id"]))
    plan=list(requests(raw))
    model=Runtime(answers=("true","false"))
    assert [model.tok.decode([i]) for i in model.options]==["true","false"]
    def length(q):
        return len(model.tok.apply_chat_template([dict(role="user",content=q)],tokenize=True,
                                                 add_generation_prompt=True))
    def prompt(r,q):
        s=q+ops.SUFFIX+r["text"][:1400]
        while length(s)>=768:
            s=s[:-64]
        return s
    routes=[menu(ASK[k][f],order) for _,_,k,f,order in plan]
    meta=dict(requests=len(plan),documents=len(raw),route_input=sum(map(length,routes)))
    chosen=select_tool(model,routes)
    model.tok=ops.Syntax(model.tok)
    specs=torch.load(phase(47)/"state.pt",weights_only=True,map_location="cuda")
    assert len(specs["weights"])==len(OPS)==3
    raw_questions=[]
    assignments=[]
    results=[]
    for (batch,docs,k,f,order),code in zip(plan,chosen,strict=True):
        selected=order[code]
        query=ASK[k][f]
        lookup=OPS[choose_words(query)]
        results.append(dict(batch=batch,ids=[x["id"] for x in docs],month=docs[0]["date"][:7],
                            op=k,form=f,order=order,choice=selected,lexical_choice=lookup,values={}))
        raw_questions.extend(prompt(r,query) for r in docs)
        assignments.extend([OPS.index(selected)]*4)
    assert len(results)==len(plan)
    fixed=[prompt(r,ops.QUESTIONS[k]) for r in raw for k in OPS]
    key=[(x["id"],k) for x in raw for k in OPS]
    fixed_options=torch.tensor([OPS.index(k) for _,k in key],device="cuda")
    assert len(fixed)==len(raw_questions)==len(raw)*3
    meta.update(canonical_input=sum(map(length,fixed)),direct_input=sum(map(length,raw_questions)),
                queries_per_pass=len(fixed),outputs=len(routes)+6*len(fixed))
    for arm in ("frozen","protect","soft","registry","raw_bound","direct"):
        print("native",arm,flush=True)
        if arm=="frozen":
            adapter=None
        elif arm in ("protect","soft"):
            prior=torch.load(phase(43 if arm=="protect" else 45)/"state.pt",weights_only=True,map_location="cuda")
            adapter=map_to_offset(prior["w"],prior["scale"],model.head,arm)
            del prior
        else:
            forced=(fixed_options if arm=="registry" else
                    torch.tensor(assignments,device="cuda") if arm=="raw_bound" else None)
            adapter=Bank(specs,model.head,forced=forced)
        direct=arm in ("raw_bound","direct")
        _,scores,indices=model.collect(raw_questions if direct else fixed,adapter,progress=1536)
        assert torch.isfinite(scores).all()
        flags=(indices==0).tolist()
        if direct:
            assert arm!="raw_bound" or assignments==adapter.trace
            for i,row in enumerate(results):
                row["values"][arm]=flags[4*i:4*i+4]
                if arm=="direct":
                    row["direct_choices"]=[OPS[v] for v in adapter.trace[4*i:4*i+4]]
        else:
            cache=dict(zip(key,flags,strict=True))
            for row in results:
                row["values"][arm]=[cache[x,row["choice"]] for x in row["ids"]]
                if arm=="registry":
                    row["values"]["known"]=[cache[x,row["op"]] for x in row["ids"]]
                    row["values"]["lexical"]=[cache[x,row["lexical_choice"]] for x in row["ids"]]
            if arm=="registry":
                assert adapter.trace==fixed_options.tolist()
    for r in results:
        assert len(r["values"])==8
        r["delivered"]={a:sum(v) for a,v in r["values"].items()}
    (HERE/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results))
    meta.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                actual_canonical_calls=len({(x,r["choice"]) for r in results for x in r["ids"]}))
    (HERE/"complete.json").write_text(json.dumps(meta))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
