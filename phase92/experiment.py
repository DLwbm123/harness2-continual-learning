"""Capture a single forward, then repair historical generated spans after the batch closes."""
from program92 import HERE,stage,batches,norm,query,units,WAYS,span,targets
from collections import defaultdict
import json
import time
import sys
import torch
from torch.nn import functional as F
from intervals import Job,Moments
sys.path.insert(0,str(stage(66)))
from writer import unhook


def tick():
    torch.cuda.synchronize()
    return time.monotonic()


def tokenize(tok,item):
    q,k,line,words=item
    message=[dict(role="user",content=q)]
    raw=tok.apply_chat_template(message,tokenize=False,add_generation_prompt=True)
    start=raw.index(q)+k
    assert raw[start:start+len(line)]==line
    d=tok(raw,add_special_tokens=False,return_offsets_mapping=True)
    ids=d["input_ids"]
    assert ids==tok.apply_chat_template(message,tokenize=True,add_generation_prompt=True)
    assert 0<len(ids)<768
    places=[]
    for a,b in words:
        i=start+b-1
        places.append(max(j for j,(x,y) in enumerate(d["offset_mapping"]) if x<=i<y))
    return ids,places


def capture(job,name,items):
    m=job.model
    samples=[]
    def hook(layer,args,result):
        a,b=result
        r=m.runner
        keys=list(r.input_batch.req_ids)
        cuts=r.query_start_loc.np[:len(keys)+1].tolist()
        n=cuts[-1]
        samples.append((keys,cuts,r.input_ids.gpu[:n].clone(),r.positions.gpu[:n].clone(),
                        a[:n].clone(),b[:n].clone()))
    handle=m.root.model.layers[31].register_forward_hook(hook)
    xs=[]
    flags=[]
    total=0
    then=tick()
    try:
        with unhook(m):
            for first in range(0,len(items),16):
                packed=[tokenize(m.tok,q) for q in items[first:first+16]]
                requests=[dict(prompt_token_ids=r) for r,_ in packed]
                samples.clear()
                outputs=m.llm.generate(requests,m.params,use_tqdm=False)
                seen={}
                assert len(outputs)==len(packed)
                for keys,cuts,codes,positions,main,residual in samples:
                    for rid,i,j in zip(keys,cuts[:-1],cuts[1:],strict=True):
                        assert rid not in seen
                        seen[rid]=(codes[i:j].tolist(),positions[i:j].tolist(),main[i:j],residual[i:j])
                for o,(tokens,indices) in zip(outputs,packed,strict=True):
                    ids,pos,u,v=seen.pop(o.request_id)
                    assert ids==o.prompt_token_ids==tokens and pos==list(range(len(ids)))
                    x=F.normalize(u[indices].float()+v[indices].float())
                    xs.append(x)
                    total+=len(tokens)
                    flags.append(int(m.options.index(o.outputs[0].token_ids[0])==0))
                assert not seen
                if first%2048==0:
                    print("prefill",name,first+len(packed),len(items),flush=True)
    finally:
        handle.remove()
    x=torch.cat(xs)
    assert len(x)==sum(len(p[-1]) for p in items) and x.isfinite().all()
    job.cost["parts"].append(dict(name=name,n=len(items),tokens=total,units=len(x),seconds=tick()-then))
    return x,flags


def prompts(cases,specs,indices):
    items=[]
    slots=[]
    sequences=defaultdict(list)
    for t in range(8):
        for i in indices:
            case=cases[i]
            if len(case["turns"])<=t:
                continue
            prev,now=case["turns"][t]
            spec=specs[case["spec"]]
            line=norm(now)
            words=units(line)
            for k,field in enumerate(spec["fields"]):
                sequences[i,k].append((len(items),t,line,words))
                slots.append((i,t,k))
                items.append((*query(spec,field,prev,line),line,words))
    return items,slots,sequences


def teacher(name,indices):
    data={}
    with (stage(83)/"decisions.jsonl").open() as f:
        for row in f:
            if row.startswith('["'+name+'"'):
                tag,i,turns=json.loads(row)
                assert name==tag and i not in data
                data[i]=[p[0] for p in turns]
    assert set(data)==set(indices)
    return data


class Heads:
    def __init__(self,dev):
        self.shared=[a for a in WAYS if a!="anchored"]
        self.all=Moments(2048,3*len(self.shared),dev)
        self.only=Moments(2048,3,dev)
        self.weights=None

    def fit(self,x,labels,ok):
        y=torch.tensor([labels[a] for a in WAYS],device=x.device,dtype=x.dtype)
        merged=torch.cat([y[WAYS.index(a)] for a in self.shared],dim=1)
        subset=y[WAYS.index("anchored")]
        mask=torch.tensor(ok,device=x.device,dtype=x.dtype)
        assert len(x)==len(mask)==len(merged)==len(subset)
        for i in range(0,len(x),4096):
            take=slice(i,i+4096)
            self.all.add(x[take],merged[take])
            self.only.add(x[take],subset[take],mask[take])
        w=dict(zip(self.shared,self.all.fit(.01).split(3,dim=1),strict=True))
        w["anchored"]=self.only.fit(.01)
        self.weights=torch.cat([w[a] for a in WAYS],1)

    def predict(self,x,flags,slots,items,cases,specs,indices):
        outcomes={i:[[None]*len(specs[cases[i]["spec"]]["fields"]) for _ in cases[i]["turns"]] for i in indices}
        scores=None
        if self.weights is not None:
            scores=(x@self.weights).view(len(x),len(WAYS),3)
            assert scores.isfinite().all()
            scores=scores.cpu().numpy()
        begin=0
        for (i,t,k),y,detail in zip(slots,flags,items,strict=True):
            words=detail[-1]
            end=begin+len(words)
            row=[y]
            if scores is not None:
                for column in range(len(WAYS)):
                    left,right=span(scores[begin:end,column].tolist())
                    row.append([words[left][0],words[right][1]])
            outcomes[i][t][k]=row
            begin=end
        assert begin==len(x)
        return outcomes


def process(job,state,d,indices,name,train):
    cases=d["history" if train else "dev"]
    specs=d["specs"]
    qs,slots,seq=prompts(cases,specs,indices)
    x,flags=capture(job,name,qs)
    t=tick()
    rows=state.predict(x,flags,slots,qs,cases,specs,indices)
    job.cost["parts"][-1].update(readout=tick()-t)
    if train:
        start=tick()
        # The only access to historical values and generated proposals is after prediction.
        old=teacher(name,indices)
        labels,ok,counts=targets(seq,old,d["feedback"])
        state.fit(x,labels,ok)
        counts.update(seconds=tick()-start)
        job.cost["updates"].append(counts)
    print("processed",name,len(rows),round(tick()-job.start,1),flush=True)
    return [[name,i,rows[i]] for i in indices]


@torch.no_grad()
def main():
    d=json.loads((stage(83)/"inputs.json").read_text())
    specs=d["specs"]
    hist,dev=[batches([specs[q["spec"]]["service"] for q in d[a]]) for a in ("history","dev")]
    job=Job(HERE,"YN")
    heads=Heads(job.u.device)
    job.cost.update(updates=[],moment_bytes=heads.only.size()+heads.all.size())
    logs=[]
    for t,group in enumerate(hist):
        logs+=process(job,heads,d,group,f"arrival{t}",True)
        for j in ([6,*range(6)] if t==6 else [t]):
            logs+=process(job,heads,d,dev[j],f"dev{t}" if j==t else f"last{j}",False)
    job.end(logs)


if __name__=="__main__":
    main()
