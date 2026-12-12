"""Prequential expert selection. No semantic targets or future assignments are used."""
from pathlib import Path
import sys
import math
import random
import torch
from torch import nn
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase61").is_dir() else "trial")+str(i))
sys.path.insert(0,str(stage(61)))
from updates import (Job,Change,Apply,ALPHABET,Bank,support,check,prompt,initial,residual)
from slow import initial_scores,Offset
from policy import fit,base_state

EXPERT=("frequent","random","gain","positive")
OTHER=("slot","nonlinear")
EXTRA=(*EXPERT,*OTHER)
ARMS=("frozen","vote","shared",*EXTRA)


def length(a):
    return a.square().sum(1).mean().clamp_min(1.e-12).sqrt()


def known_positions(ids,e):
    return (ids==e).nonzero(as_tuple=True)


def summary(ids,z,experts,scales):
    if not experts:
        return z.new_empty((len(z),0))
    key=ids.new_full((128,),len(experts))
    key[experts]=torch.arange(len(experts),device=ids.device)
    index=key[ids]
    rows,cols=(index<len(experts)).nonzero(as_tuple=True)
    out=z.new_zeros((len(z),len(experts),z.size(2)))
    out[rows,index[rows,cols]]=z[rows,cols]/scales[ids[rows,cols],None]
    return out.flatten(1)


def positions(z):
    return z[:,:4].flatten(1)


class Projection:
    def __init__(self,n,device):
        g=torch.Generator(device=device).manual_seed(622)
        self.fixed=torch.randn((n,3072),generator=g,device=device)

    def score(self,x):
        return F.relu((x-self.mean)@self.fixed)


class Candidate:
    def __init__(self,device):
        self.device=device
        self.expert={}
        self.net=[0]*128
        self.changes=[0]*128
        self.random=list(range(128))
        random.Random(621).shuffle(self.random)
        self.proj=Projection(2048,device)
        self.learned={}
        self.selected={}
        self.scale=torch.ones(128,device=device)

    def apply(self,a,x,ids,z):
        if a=="slot":
            return positions(z)@self.learned[a]/self.slot_scale
        if a=="nonlinear":
            return self.proj.score(x)@self.learned[a]/self.proj_scale
        return summary(ids,z,self.selected[a],self.scale)@self.learned[a]

    def predict(self,x,v,ids,z):
        core=v+x@self.shared
        pred={"shared":core.argmax(1)}
        for a in EXTRA:
            pred[a]=(core+self.apply(a,x,ids,z)).argmax(1)
        trials={}
        for e,w in self.expert.items():
            rows,cols=known_positions(ids,e)
            if len(rows):
                trials[e]=(rows,(core[rows]+z[rows,cols]@w/self.scale[e]).argmax(1))
        return pred,trials

    def observe(self,mask,ref,trial):
        for e,(rows,y) in trial.items():
            self.net[e]+=int(mask[rows,y].sum()-mask[rows,ref[rows]].sum())
            self.changes[e]+=int((ref[rows]!=y).sum())

    def learn(self,x,v,y,ids,z):
        b=residual(v,y)
        self.shared=fit(x,b)
        remainder=b-x@self.shared
        counts=torch.bincount(ids.flatten(),minlength=128).tolist()
        eligible=[e for e,n in enumerate(counts) if n>=32]
        assert len(eligible)>=4
        by_count=sorted(eligible,key=lambda e:(-counts[e],e))
        by_score=sorted(by_count,key=lambda e:-self.net[e])
        self.selected=dict(frequent=by_count[:4],random=[e for e in self.random if e in eligible][:4],
                           gain=by_score[:4],positive=[e for e in by_score[:4] if self.net[e]>0])
        self.expert={}
        for e in eligible:
            rows,cols=known_positions(ids,e)
            part=z[rows,cols]
            self.scale[e]=length(part)
            self.expert[e]=fit(part/self.scale[e],remainder[rows])
        for a in EXPERT:
            active=self.selected[a]
            match=next((n for n in EXPERT[:EXPERT.index(a)] if self.selected[n]==active),None)
            if match:
                self.learned[a]=self.learned[match]
            elif active:
                self.learned[a]=fit(summary(ids,z,active,self.scale),remainder)
            else:
                self.learned[a]=x.new_empty((0,len(ALPHABET)))
        self.slot_scale=length(positions(z))
        self.learned["slot"]=fit(positions(z)/self.slot_scale,remainder)
        self.proj.mean=x.mean(0)
        p=self.proj.score(x)
        self.proj_scale=length(p)
        self.learned["nonlinear"]=fit(p/self.proj_scale,remainder)
        return dict(ids=self.selected,eligible=len(eligible),
                    scores={str(e):[counts[e],self.net[e],self.changes[e]] for e in eligible},
                    params={a:int(self.learned[a].numel()) for a in EXTRA},
                    screening_bytes=sum(w.numel()*w.element_size() for w in self.expert.values()))


class Add(Offset):
    """In the expert arms h contributes only to the original shared adjustment."""
    def __init__(self,model,a,job):
        nn.Module.__init__(self)
        self.model,self.a,self.b=model,a,job.b
        self.branches=[]

    def forward(self,ids,z,h):
        base=(h@self.model.shared)/math.sqrt(h.size(1))
        if self.a=="nonlinear":
            rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
            extra=self.model.apply(self.a,F.normalize(h),ids,z)*rms
        else:
            extra=self.model.apply(self.a,None,ids,z.float())
        self.branches.extend((extra.abs().sum(1)>0).tolist())
        return (base+extra)@self.b
