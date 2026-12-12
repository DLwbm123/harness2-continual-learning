"""Compute each intervention before reading the current feedback. Native identity uses identical selectors."""
from spec76 import stage,HERE,ARMS
import sys
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(stage(75)))
import design  # Resolves the original pass dependencies first.
from packing import last_word,BATCH,Job,ALPHABET,prompt,frozen
from revision import Apply,Offset,Direct,check
from scopes import Loop,support


class Selected(Offset):
    def __init__(self,job,weights,chosen):
        nn.Module.__init__(self)
        self.u,self.b=job.u,job.b
        self.weights=weights
        self.chosen=chosen
        self.i=0

    def forward(self,ids,z,h):
        route=self.chosen[self.i:self.i+len(h)]
        self.i+=len(h)
        assert len(h)==len(route)
        x=F.normalize(h)
        target=x.new_zeros(len(x),len(self.u))
        for r in route.unique().tolist():
            if r>=0:
                m=torch.where(route==r)[0]
                target[m]=x[m]@self.weights[r]
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        update=(target*rms-h@self.u.T)@self.b
        return update.masked_fill(route[:,None]<0,0.)


def choose(job,loop,d):
    x,v,raw=d["x"],d["v"],d["y"]
    proposed=loop.before(x,v,raw)
    if not loop.rooms:
        return proposed,None,raw.new_zeros(len(ARMS))
    gate,best,single,sep=proposed[:,-4:].unbind(1)
    def run(mod):
        outputs=[]
        for a,b in zip(d["main"].split(BATCH),d["skip"].split(BATCH),strict=True):
            h=a.float()+b.float()
            outputs.append(last_word(job,a,b,mod(None,None,h)))
        return torch.cat(outputs)
    def emit(weights,route):
        y=run(Selected(job,weights,route))
        return torch.where(route>=0,y,raw)
    common=run(Direct(job,loop.w))
    fixed=[s.fixed for s in loop.rooms]
    revised=[s.revised for s in loop.rooms]
    each=[s.fixed for s in loop.singletons]
    always=emit(revised,best)
    selected=torch.where(gate>=0,always,raw)
    results=[raw,run(Apply(loop.bank,"vote",job)),common,torch.where(loop.active[raw],common,raw),
             torch.where(gate>=0,common,raw),emit(fixed,gate),always,emit(revised,single),
             emit(each,sep),selected]
    assert ARMS==("frozen","vote","global","frequent","shared","anchor","always","single","separate","scope")
    chosen=torch.stack(results,1)
    delta=(chosen!=proposed[:,:len(ARMS)]).sum(0)
    return torch.cat([chosen,proposed[:,-4:]],1),Selected(job,revised,gate),delta
