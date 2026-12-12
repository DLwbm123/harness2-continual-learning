"""Causal intervention. A single short path computes all future estimates before any replacement."""
import sys
from functools import partial
from plan82 import stage
import math
import torch
import torch.nn.functional as F
sys.path.insert(0,str(stage(64)))
from transfer import (Job,Direct,ALPHABET,check,initial_scores,prompt,brief,fit,code,
                      Bank,support,reconstruct)


def summarize(main,skip,cuts):
    total=int(cuts[-1])
    seq=F.normalize(main[:total].float()+skip[:total].float())
    ends=cuts[1:]-1
    assert (ends>cuts[:-1]).all()
    prefixes=F.pad(seq.cumsum(0),(0,0,1,0))
    pooled=F.normalize(prefixes[ends]-prefixes[cuts[:-1]])
    return torch.cat((seq[ends],pooled),dim=1)/math.sqrt(2.)


class Early(Direct):
    def __init__(self,job,w,owner):
        super().__init__(job,w)
        self.owner=owner

    def forward(self,ids,z,h):
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        scores=self.owner.x@self.w
        self.pred.extend(scores.argmax(1).tolist())
        return (scores*rms-h@self.u.T)@self.b


class Stream:
    def __init__(self,job):
        self.job=job
        layers=job.model.root.model.layers
        assert len(layers)==48
        self.handles=[layers[31].register_forward_hook(self.step)]
        for k in range(32,48):
            self.handles.append(layers[k].self_attn.register_forward_hook(partial(self.attend,k-30)))

    def step(self,layer,args,result):
        main,skip=result
        r=self.job.model.runner
        n=len(r.input_batch.req_ids)
        cuts=r.query_start_loc.gpu[:n+1].long()
        self.ends=cuts[1:]-1
        self.depth=1
        mode=self.mode
        if mode=="teacher":
            self.capture[0].append(main[self.ends].clone())
            self.capture[1].append(skip[self.ends].clone())
            return
        if mode in ("long","short","direct"):
            return
        self.x=summarize(main,skip,cuts)
        if mode=="student":
            self.saved.append(self.x)
            return
        if mode=="early":
            return
        z=self.x[:,:2048]*math.sqrt(2.) if mode=="position" else self.x
        if mode!="means":
            self.output=self.estimate(z).to(main.dtype).reshape(n,18,2048)
        if mode!="attention":
            init=self.mu if mode in ("means","mean_state") else self.output
            main[self.ends]=init[:,0]
            skip[self.ends]=init[:,1]

    def attend(self,k,layer,args,result):
        assert k==self.depth+1 and isinstance(result,torch.Tensor)
        self.depth=k
        if self.mode=="teacher":
            self.capture[k].append(result[self.ends].clone())
        elif self.mode in ("means","mean_attention"):
            result[self.ends]=self.mu[:,k]
        elif self.mode in ("attention","mean_state","position","predict"):
            result[self.ends]=self.output[:,k]
        if k==17:
            self.count+=len(self.ends)

    def run(self,name,mode,qs,w=None,est=None):
        self.mode=mode
        self.count=0
        self.saved=[]
        self.capture=[[] for _ in range(18)]
        self.estimate=est
        if est is not None:
            self.mu=est.base.reshape(1,18,2048).to(torch.bfloat16)
        cls=Early if mode=="early" else Direct
        more=(self,) if mode=="early" else ()
        edit=None if w is None else cls(self.job,w,*more)
        features,answers=self.job.forward(name,qs,edit)
        assert self.count==len(qs)==len(answers)
        if edit is not None:
            assert len(edit.pred)==len(qs)
            self.job.cost["rounding"][name]=sum(x!=y for x,y in zip(answers,edit.pred,strict=True))
        self.estimate=None
        if mode=="teacher":
            layers=[torch.cat(rows) for rows in self.capture]
            self.capture=[]
            assert all(u.shape==(len(qs),2048) and u.dtype==torch.bfloat16 for u in layers)
            x,v=initial_scores(features,self.job.u)
            return answers,(layers,x,v)
        if mode=="student":
            x,_=initial_scores(features,self.job.u)
            values=torch.cat(self.saved)
            assert values.shape==(len(qs),4096)
            self.saved=[]
            return answers,(values,x)
        return answers,None
