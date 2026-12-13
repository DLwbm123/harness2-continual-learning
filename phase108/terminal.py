"""Replay only the deterministic terminal operation. Audit against sampled actual vLLM calls."""
from plan108 import *
from native107 import Selected,Job,ALPHABET,brief,initial_scores
import torch
import torch.nn.functional as F
import math


class Readout:
    def __init__(self,folder,questions):
        prior=sys.executable
        try:
            sys.executable="python"
            self.job=Job(folder,ALPHABET)
        finally:
            sys.executable=prior
        self.questions=[brief(q) for q in questions]
        fields,y=self.job.forward("frozen",self.questions)
        self.x,_=initial_scores(fields,self.job.u)
        self.a,self.b=fields[:2]
        self.h=self.a.float()+self.b.float()
        self.scale=(self.h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        self.subtract=self.h@self.job.u.T
        self.cold=torch.tensor(y,dtype=torch.uint8,device=self.x.device)
        self.rank=torch.tensor(self.job.model.options,device=self.x.device).argsort()
        self.ix=torch.arange(len(self.questions),device=self.x.device)

    def apply(self,w):
        centered=(w-w.mean(-1,keepdim=True))*math.log(9.*(K-1))
        scores=self.x@centered
        margin=(scores*self.scale-self.subtract)@self.job.b
        raw=(self.a.float()+margin).to(self.a.dtype)
        shape=raw.shape
        skip=self.b.expand_as(raw).contiguous().clone()
        norm,_=self.job.model.norm.forward(raw.reshape(-1,shape[-1]),skip.reshape(-1,shape[-1]))
        v=F.linear(norm,self.job.model.head[1])
        return self.rank[v[:,self.rank].argmax(1)].view(*shape[:-1]).byte()

    def verify(self,heads,route,z,n):
        # Preserve both the original 16-row prefill batch and its order.
        p=(n*73+11)%(D//16)*16
        sl=slice(p,p+16)
        layer=Selected(self.job,torch.stack(heads),route[sl])
        _,actual=self.job.forward("sample",self.questions[sl],layer)
        assert layer.i==16
        return [p,actual,z[sl].tolist()]
