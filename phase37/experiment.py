"""Independent local bulletin extraction, then replay the observed prefixes in order."""
import json
import time
from context import HERE,DOMAINS,phase,plan,public_stream,prepare,explain,decisions
from engine import Native
from adapter import ExpertDelta
import torch


def parse(model,domain,records):
    from vllm import SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    options=list(DOMAINS[domain])
    props={"participates":{"type":"boolean"},"status":{"type":"string","enum":options}}
    schema=dict(type="object",properties=props,required=list(props),additionalProperties=False)
    def make(rec):
        text=("Read one local operations bulletin. Does the office implement this cycle's order "
              "(even if it repeats a setting)? Give participates as a boolean and status as the "
              "active category. Return JSON only. "+json.dumps(dict(office=rec["site"],categories=options,
                                                                    bulletin=rec["text"])))
        return {"prompt_token_ids":model.tok.apply_chat_template([dict(role="user",content=text)],
                                                                tokenize=True,add_generation_prompt=True)}
    for i in range(0,len(records),96):
        chunk=records[i:i+96]
        prompts=[make(x) for x in chunk]
        params=[SamplingParams(temperature=.4,top_p=.95,max_tokens=96,seed=x["seed"],
                               guided_decoding=GuidedDecodingParams(json=schema)) for x in chunk]
        replies=model.llm.generate(prompts,params,use_tqdm=False)
        assert len(replies)==len(chunk)
        for output,record,question in zip(replies,chunk,prompts):
            assert output.prompt_token_ids==question["prompt_token_ids"]
            answer=json.loads(output.outputs[0].text)
            assert set(answer)==set(props) and type(answer["participates"]) is bool and answer["status"] in options
            record.update(parsed=answer,nin=len(output.prompt_token_ids),nout=len(output.outputs[0].token_ids))
        if i%480==0:
            print(domain,i+len(chunk),"/",len(records),flush=True)


def run():
    start=time.time()
    model=Native()
    for handle in model.handles:
        handle.remove()
    for domain,index,seq in plan():
        path=HERE/f"read-{domain}-{index}.json"
        if path.exists():
            continue
        records=[dict(domain=domain,index=index,cycle=cycle,step=step,site=s,text=text,initial=initial,
                      seed=370000+list(DOMAINS).index(domain)*10000+index*100+cycle*6+step)
                 for initial,cycle,step,s,text in public_stream(domain,index,seq)]
        parse(model,domain,records)
        assert len(records)==96
        for r in records:
            del r["text"]
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(records))
        tmp.replace(path)
        print("finished reading",domain,index,flush=True)
    model.handles=[model.mlp.gate.register_forward_hook(model.on_router),
                   model.mlp.register_forward_hook(model.on_experts),
                   model.norm.register_forward_pre_hook(model.on_norm),
                   model.norm.register_forward_hook(model.on_output)]
    adapter=ExpertDelta().cuda()
    adapter.load_state_dict(torch.load(phase(36)/"delta.pt",weights_only=True,map_location="cuda"))
    rows=[]
    for domain,index,seq in plan():
        observations=json.loads((HERE/f"read-{domain}-{index}.json").read_text())
        group=list(prepare(observations))
        assert len(group)==120
        rows.extend(dict(domain=domain,index=index,**r) for r in group)
    active=[r for r in rows if r["info"] is not None]
    prompts=[explain(r["info"],rev) for r in active for rev in (False,True)]
    print("eligible",len(active),flush=True)
    usage={}
    for name,adapt in (("frozen",None),("learned",adapter)):
        then=time.time()
        _,scores,_=model.collect(prompts,adapt,progress=1024)
        diff=(scores[:,0]-scores[:,1]).reshape(-1,2)
        delta=(diff[:,0]-diff[:,1])/2
        assert len(delta)==len(active) and torch.isfinite(delta).all()
        for r,d in zip(active,delta.tolist()):
            r[name]=d
        usage[name]=time.time()-then
    cost=dict(total=0,at_conflict=0)
    for r in rows:
        selected,conflict=decisions(r,r.get("frozen"),r.get("learned"))
        r.update(decisions=selected,conflict=conflict)
        if r["info"] is not None:
            count=sum(len(model.tok.apply_chat_template([dict(role="user",content=explain(r["info"],rev))],
                                                         tokenize=True,add_generation_prompt=True))
                      for rev in (False,True))
            cost["total"]+=count
            if conflict:
                cost["at_conflict"]+=count
    assert len(rows)==8640
    (HERE/"actions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (HERE/"complete.json").write_text(json.dumps(dict(streams=72,read=6912,sites=len(rows),eligible=len(active),
            conflict=sum(r["conflict"] for r in rows),tokens=cost,runtime=usage,seconds=time.time()-start,
            peak=torch.cuda.max_memory_allocated())))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    run()
