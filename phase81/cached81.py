"""Actual scheduled suffixes and in-band prefix hit counts for vLLM 0.10.2."""
from schedule81 import verify
from online import Job,stamp,ALPHABET
from policy import Runtime,heads
from engine import BATCH,join
from unittest.mock import patch
import time
import torch


class Cached(Runtime):
    def __init__(self,answers):
        import vllm
        cls=vllm.LLM

        def build(**options):
            assert options["enable_prefix_caching"] is False
            options["enable_prefix_caching"]=True
            return cls(**options)
        with patch.object(vllm,"LLM",build):
            super().__init__(answers=answers)

    def reset(self,scope,reuse):
        self.llm.reset_prefix_cache()
        self.scope=scope
        self.reuse=reuse
        self.serial=0

    def salt(self):
        self.serial+=1
        return self.scope+("-0" if self.reuse else "-"+str(self.serial))

    def on_router(self,layer,args,output):
        super().on_router(layer,args,output)
        r=self.runner
        q=r.query_start_loc.np
        reqs=r.input_batch.req_ids
        for i,req in enumerate(reqs):
            offset=int(r.input_batch.num_computed_tokens_cpu[i])
            self.layout.append((req,offset,int(q[i+1]-q[i])))
        self.positions.append(r.positions.gpu[:int(q[len(reqs)])].clone())

    @torch.no_grad()
    def measure(self,prompts,adapter):
        start=stamp(self.head[0])
        results,decisions,logits=[],[],[]
        detail=[]
        self.adapter=adapter
        generated=0.
        try:
            for first in range(0,len(prompts),BATCH):
                texts=prompts[first:first+BATCH]
                ids=[self.tok.apply_chat_template([{"role":"user","content":p}],
                     tokenize=True,add_generation_prompt=True) for p in texts]
                assert all(0<len(row)<768 for row in ids)
                self.returned.clear()
                self.layout=[]
                self.positions=[]
                reqs=[{"prompt_token_ids":row,"cache_salt":self.salt()} for row in ids]
                before=stamp(self.head[0])
                out=self.llm.generate(reqs,self.params,use_tqdm=False)
                generated+=stamp(self.head[0])-before
                tokens=torch.cat([x[2] for x in self.returned]).tolist()
                positions=torch.cat(self.positions).tolist()
                sizes,indices=verify(ids,out,self.layout,tokens,positions,self.reuse)
                detail.extend(sizes)
                data=join([x[0] for x in self.returned])
                raw=torch.cat([x[1] for x in self.returned])
                if indices!=list(range(len(texts))):
                    data=tuple(x[indices] for x in data)
                    raw=raw[indices]
                results.append(data)
                logits.append(raw)
                decisions.extend(self.options.index(o.outputs[0].token_ids[0]) for o in out)
        finally:
            self.adapter=None
        feats=join(results)
        assert all(len(x)==len(prompts) for x in feats)
        assert torch.isfinite(torch.cat(logits)).all()
        self.detail=detail
        size,hits=map(sum,zip(*detail))
        info=dict(n=len(prompts),tokens=size,cached=hits,computed=size-hits,
                  generate=generated,seconds=stamp(self.head[0])-start)
        return feats,decisions,info


class Timed(Job):
    def __init__(self,dest):
        self.start=time.monotonic()
        self.dest=dest
        assert not (dest/"labels.json").exists()
        self.model=Cached(answers=tuple(ALPHABET))
        self.u,self.b=heads(self.model.head)
        self.alphabet=ALPHABET
        self.cost=dict(parts=[],trials=[])

    def forward(self,name,qs,adapter=None):
        feats,words,info=self.model.measure(qs,adapter)
        self.cost["parts"].append(dict(name=name,**info))
        return feats,words
