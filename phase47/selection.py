"""Choose a task increment at the point where it changes the model's native output."""
from pathlib import Path
import sys
import re
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def phase(n):
    return ROOT/(("phase" if (ROOT/"phase45").exists() else "trial")+str(n))
sys.path.insert(0,str(phase(45)))
from storage import (Runtime,ops,ridge,inputs,data,scale,map_to_offset,cached,CAP)
from layers import Offset

LEARNED=("pair","unpaired","shared")
FIXED=("lexical","known")
CONTROLS=("protect","soft")


def choose_words(q):
    def words(s):
        return set(re.findall("[a-z0-9]+",s.lower()))
    x=words(q)
    old=[words(ops.QUESTIONS[k]) for k in ops.OPS]
    return max(range(len(old)),key=lambda i:len(x&old[i])/len(x|old[i]))


def direction(x0,x1,mode):
    mid=(x0.mean(0)+x1.mean(0))*.5
    if mode=="unpaired":
        x=torch.cat((x0,x1))
        x.sub_(mid)
        y=torch.cat((-x0.new_ones(len(x0)),x0.new_ones(len(x0))))
        v=ridge(x,y)
    else:
        v=ridge(x1-x0,x0.new_full((len(x0),),2.))
    bias=-(mid@v)
    assert bool(torch.isfinite(v).all() and torch.isfinite(bias))
    return v,bias


def tensor_bytes(obj):
    if torch.is_tensor(obj):
        return obj.numel()*obj.element_size()
    if isinstance(obj,(list,tuple)):
        return sum(tensor_bytes(x) for x in obj)
    if isinstance(obj,dict):
        return sum(tensor_bytes(x) for x in obj.values())
    return 8


class Bank(Offset):
    """All learned routing uses internal activations of this same prompt only."""
    def __init__(self,params,head,forced=None):
        nn.Module.__init__(self)
        weights=params["weights"]
        routes=params["routes"]
        self.count=len(weights)
        self.forced=forced
        self.trace=[]
        mode=params["mode"]
        assert len(routes)==self.count*(self.count-1)//2
        offsets=[map_to_offset(v,params["scales"],head,mode)
                 for v in list(weights)+[r[2] for r in routes]]
        self.register_buffer("a",torch.stack([x.a for x in offsets]))
        self.register_buffer("c",torch.stack([x.c for x in offsets]))
        self.register_buffer("b",offsets[0].b)
        links=self.b.new_zeros((len(routes),self.count))
        for t,(i,j,_,_) in enumerate(routes):
            links[t,i]=-1
            links[t,j]=1
        self.register_buffer("links",links)
        self.register_buffer("bias",torch.stack([r[3] for r in routes]) if routes else self.b.new_zeros(0))

    def forward(self,ids,z,h):
        # Shapes of the two terms before addition are [functions, batch].
        score=(self.a[:,ids]*z.float()[None]).sum((-2,-1))+self.c@h.T
        score=score.T
        if self.forced is not None:
            first=len(self.trace)
            winner=self.forced[first:first+len(ids)]
        elif self.count==1:
            winner=ids.new_zeros(len(ids))
        else:
            votes=torch.tanh(score[:,self.count:]+self.bias)@self.links
            winner=votes.argmax(dim=1)
        assert winner.shape==(len(ids),)
        self.trace.extend(winner.tolist())
        delta=score.gather(1,winner[:,None])
        return delta*self.b[None,:]


def new_bank(scales,mode):
    return dict(scales=scales,mode=mode,weights=[],routes=[])


@torch.no_grad()
def learn(banks,feat,comparisons,scales,y,head):
    j=len(comparisons)
    init,rhs=data(feat,y,head)
    detail={}
    for mode in LEARNED:
        if mode not in banks:
            banks[mode]=new_bank(scales,mode)
        bank=banks[mode]
        assert len(bank["weights"])==j
        now=inputs(feat,scales,mode)
        weights=ridge(now,rhs)
        bank["weights"].append(weights)
        local=dict(n=len(y),identified=int(((init+now@weights>0)==y).sum()),pairs=[])
        for i,ref in enumerate(comparisons):
            old=inputs(ref,scales,mode)
            v,b=direction(old,now,mode)
            bank["routes"].append((i,j,v,b))
            local["pairs"].append(dict(left=i,right=j,
                left_ok=int((old@v+b<0).sum()),right_ok=int((now@v+b>0).sum())))
            del old
        local["bytes"]=tensor_bytes(bank)
        assert local["bytes"]<=CAP and torch.isfinite(weights).all()
        detail[mode]=local
        del now
    return detail
