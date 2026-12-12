"""Intervene only at the current decision position. No target labels or update from these probes."""
from pathlib import Path
import sys
import json
import torch
import torch.nn.functional as F
from functools import partial
from paths import HERE,stage,HEADS,MODES
sys.path.insert(0,str(stage(64)))
from transfer import (Job,Direct,ALPHABET,check,initial_scores,prompt,brief,fit,code,Bank,
                      cached_block,support,reconstruct)


def readout(data,device):
    bank=Bank()
    for t,b in enumerate(data["train"]):
        cache=cached_block(stage(60),t,device)
        mask=support([r["receipt"] for r in b],data["tables"][t],device)
        bank.add(cache["x"],mask,cache["v"])
        del cache
    return fit(bank.x,code(reconstruct(bank,6)[0]))


def magnitude(x):
    return (x.square().mean(1,keepdim=True)+1.e-6).sqrt()


class Probe:
    def __init__(self,job):
        self.job=job
        self.captured=[[] for _ in range(18)]
        layers=job.model.root.model.layers
        assert len(layers)==48
        self.handles=[layers[31].register_forward_hook(self.step)]
        for k in range(32,48):
            self.handles.append(layers[k].self_attn.register_forward_hook(partial(self.attend,k-30)))

    def span(self):
        r=self.job.model.runner
        n=len(r.input_batch.req_ids)
        return r.query_start_loc.gpu[1:n+1].long()-1

    def ref(self,k,shift=False):
        q=self.source[k]
        return self.permuted[k][self.index] if shift else q[self.index]

    def step(self,layer,inputs,result):
        main,skip=result
        self.ends=self.span()
        self.index=slice(self.cursor,self.cursor+len(self.ends))
        self.cursor+=len(self.ends)
        self.depth=1
        if self.mode=="record":
            self.captured[0].append(main[self.ends].clone())
            self.captured[1].append(skip[self.ends].clone())
        elif self.mode=="direction":
            host=main[self.ends].float()+skip[self.ends].float()
            source=self.ref(0).float()+self.ref(1).float()
            correction=(source/magnitude(source)-host/magnitude(host))*magnitude(host)
            main[self.ends]=(main[self.ends].float()+correction).to(main.dtype)
        elif self.mode in ("state","both","identity","other_state","other_attn","mean"):
            shift=self.mode=="other_state"
            main[self.ends]=self.ref(0,shift)
            skip[self.ends]=self.ref(1,shift)

    def attend(self,k,layer,inputs,result):
        assert k==self.depth+1 and isinstance(result,torch.Tensor)
        self.depth=k
        if self.mode=="record":
            self.captured[k].append(result[self.ends].clone())
        elif self.mode in ("identity","both","attention","other_state","other_attn"):
            result[self.ends]=self.ref(k,self.mode=="other_attn")
        elif self.mode=="mean":
            result[self.ends]=self.mean[k]
        if k==17:
            self.complete+=len(self.ends)

    def run(self,name,mode,texts,w):
        self.mode=mode
        self.cursor=self.complete=0
        edit=None if w is None else Direct(self.job,w)
        feats,y=self.job.forward(name,texts,edit)
        assert self.complete==self.cursor==len(texts)
        state=initial_scores(feats,self.job.u)[0]
        if mode=="record":
            self.source=[torch.cat(items) for items in self.captured]
            self.captured=[]
            assert all(t.shape==(len(y),2048) and t.isfinite().all() for t in self.source)
            self.mean=[t.float().mean(0).to(t.dtype) for t in self.source]
            self.permuted=[t.roll(-1,0) for t in self.source]
            self.target=state
            self.job.cost["record_bytes"]=sum(t.element_size()*t.numel() for t in self.source)
        dist=(self.target-state).square().sum(1)
        self.job.cost["details"][name]=dict(distance=float(dist.mean()),
                 rounding=sum(i!=j for i,j in zip(y,edit.pred,strict=True)) if edit is not None else None)
        return y
