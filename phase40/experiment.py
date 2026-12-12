"""Independent local reads; predictive rollout occurs without outcome labels."""
import json
from collections import Counter,defaultdict
import time
from policy import HERE,phase,load,training,plan,packets,question,DOMAINS,replace,Prefix,rollout
from engine import Native
from adapter import ExpertDelta
from fit import solve,scores
import torch

parse=load(phase(37)/"experiment.py","reader37").parse
fit=load(phase(38)/"experiment.py","learning38")


def read_all(model):
    for h in model.handles:
        h.remove()
    readings=[]
    for domain,index,seq,form in plan():
        path=HERE/f"read-{domain}-{index}.json"
        if not path.exists():
            group=list(packets(domain,index,seq,form))
            parse(model,domain,group)
            assert len(group)==96
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(group))
            tmp.replace(path)
        group=json.loads(path.read_text())
        assert len(group)==96
        readings.extend(group)
        print("read",len(readings),flush=True)
    return readings


def train(model,meta):
    train_groups=list(training())
    train=[x for g in train_groups for x in g]
    prompts=[x["prompt"] for x in train]
    memory=Counter()
    twins=[]
    idx=[]
    for i,x in enumerate(train):
        if x["identified"] is not None:
            memory[x["key"]]+=1 if x["identified"] else -1
            twins.append(x["twin"])
            idx.append(i)
    def length(p):
        return len(model.tok.apply_chat_template([dict(role="user",content=p)],tokenize=True,add_generation_prompt=True))
    meta["source"]=dict(n=len(train),supervised=len(idx),nin=sum(map(length,prompts)),
                        extra_input=sum(map(length,twins)),templates=len(memory))
    feats,_,_=model.collect(prompts,progress=1024)
    fit.HERE=HERE
    meta["updates"]=fit.fit("identified",train_groups,(feats,model.head))
    adapter=ExpertDelta().cuda()
    adapter.load_state_dict(torch.load(HERE/"identified-1728.pt",map_location="cuda",weights_only=True))
    counter,_,_=model.collect(twins,progress=1024)
    joined=tuple(torch.cat([a[idx],b]) for a,b in zip(feats,counter))
    yes=torch.tensor([train[i]["identified"] for i in idx],device="cuda")
    shared,details=solve(joined,model.head,yes.repeat(2),pooled=True)
    meta["shared"]=details
    torch.save(shared,HERE/"shared.pt")
    (HERE/"templates.json").write_text(json.dumps(memory))
    return memory,adapter,shared


def main():
    start=time.time()
    meta={}
    model=Native(answers=("true","false"))
    original=model.tok
    model.tok=Prefix(original)
    memory,adapter,shared=train(model,meta)
    model.tok=original
    observations=read_all(model)
    assert len(observations)==13824
    model.handles=[model.mlp.gate.register_forward_hook(model.on_router),
                   model.mlp.register_forward_hook(model.on_experts),
                   model.norm.register_forward_pre_hook(model.on_norm),
                   model.norm.register_forward_hook(model.on_output)]
    model.tok=Prefix(original)
    templates=0
    vocab=[original.decode([v]) for v in model.options]
    assert vocab==["true","false"]
    meta.update(one_pass_input=0,unmatched_input=0)
    for start_ix in range(0,len(observations),1536):
        part=observations[start_ix:start_ix+1536]
        texts=[question(r["text"],r["site"],DOMAINS[r["domain"]]) for r in part]
        cache,_,off=model.collect(texts,progress=1024)
        pooled=scores(cache,model.head,shared)
        _,_,on=model.collect(texts,adapter,progress=1024)
        for record,p,pool,old,new in zip(part,texts,pooled,off.tolist(),on.tolist(),strict=True):
            n=len(model.tok.apply_chat_template([dict(role="user",content=p)],tokenize=True,add_generation_prompt=True))
            key=replace(record.pop("text"),DOMAINS[record["domain"]],True)
            cnt=memory[key]
            orig,trained=(vocab[x]=="true" for x in (old,new))
            record.update(frozen=orig,adapter=trained,memory=(cnt>0 if cnt else orig),
                          dual=(cnt>0 if cnt else trained),shared=(cnt>0 if cnt else pool),match=bool(cnt))
            meta["one_pass_input"]+=n
            if cnt:
                templates+=1
            else:
                meta["unmatched_input"]+=n
        print("scoped",start_ix+len(part),flush=True)
    grouped=defaultdict(list)
    for r in observations:
        grouped[r["domain"],r["index"]].append(r)
    assert len(grouped)==144
    with (HERE/"decisions.jsonl").open("w") as f:
        for domain,index,seq,form in plan():
            group=grouped[domain,index]
            rows=list(rollout(group))
            assert len(rows)==120
            for r in rows:
                f.write(json.dumps(dict(domain=domain,index=index,form=form,**r))+"\n")
    (HERE/"calls.jsonl").write_text("".join(json.dumps(r)+"\n" for r in observations))
    meta.update(seconds=time.time()-start,peak=torch.cuda.max_memory_allocated(),
                streams=len(grouped),visits=len(observations),templates=templates)
    (HERE/"complete.json").write_text(json.dumps(meta))
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
