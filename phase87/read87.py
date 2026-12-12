"""Apply the locked algorithm with any catalog width. Group markers are never inputs."""
from case87 import BASE,stage
from compile86 import Union,Room
from ablate import decode
from memory84 import Adaptive,Bank,fit_readout,reconstruct,emit,vector,BATCH,last_word
import math
import torch
from torch.nn import functional as F


def old_room(z,memory,window=32):
    if not memory:
        return torch.full_like(z,-1)
    h=torch.stack([r.h for r in memory]).double()
    m,k=h.shape
    prefix=F.pad(F.one_hot(z,k).double().cumsum(0),(0,0,1,0))
    i=torch.arange(1,len(z)+1,device=z.device)
    n=prefix[1:]-prefix[(i-window).clamp_min(0)]
    a=n.new_tensor(.5)
    b=torch.lgamma(a*k)-torch.lgamma(a*k+n.sum(1))+(torch.lgamma(n+a)-torch.lgamma(a)).sum(1)
    logp=(h+.5).log()-(h.sum(1,keepdim=True)+k*.5).log()
    top,j=(n@logp.T).max(1)
    return torch.where(top-b>=math.log(9*m),j,-1)


def direct(job,d,score):
    words=[]
    for a,b,target in zip(d["main"].split(BATCH),d["skip"].split(BATCH),score.split(BATCH),strict=True):
        h=a.float()+b.float()
        rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
        offset=(target*rms-h@job.u.T)@job.b
        words.append(last_word(job,a,b,offset))
    return torch.cat(words)


def alternatives(job,view,which,backup):
    d=view.data
    k=view.k
    tag=torch.zeros_like(d["v"])
    freq=torch.zeros_like(d["v"])
    for key in which.unique().tolist():
        if key<=0:
            continue
        use=which==key
        rooms=[view.rooms[i] for i in decode(key)]
        bank=torch.cat([r.bank.x for r in rooms])
        labels=torch.cat([r.last for r in rooms])
        masks=torch.cat([r.bank.mask for r in rooms])
        ids=(d["x"][use]@bank.T).topk(8,dim=1).indices
        counts=masks[ids].sum(1)
        winner=d["v"][use].masked_fill(counts!=counts.amax(1,keepdim=True),-torch.inf).argmax(1)
        tag[use]=5.*F.one_hot(winner,k).float()
        prior=torch.bincount(labels,minlength=k).float()+.5
        freq[use]=d["v"][use]+(prior/prior.sum()).log()
    return [torch.where(which>0,direct(job,d,score),backup) for score in (tag,freq)]


class Transfer:
    def __init__(self):
        self.shared=Bank()
        self.fixed=None
        self.one=[]
        self.individual=Adaptive("mixture")
        self.joint=Union()

    def before(self,job,d):
        x,z=d["x"],d["y"]
        rooms=self.individual.rooms
        new,flags,head=self.joint.before(job,d,self.fixed,rooms)
        if not rooms:
            self.score=None
            self.top=None
            self.individual.before(z,None)
            return torch.cat([z[:,None].expand(-1,len(BASE)),new],1),flags,None
        self.score=x@self.fixed
        self.top=self.score.argmax(1).cpu().numpy()
        path=self.individual.before(z.cpu().numpy(),self.top)[0]
        chosen=flags[:,0]
        active=chosen>=0
        gate=old_room(z,self.one)
        p=dict(frozen=z)
        p["old_local"]=emit(job,d,gate,[r.revised for r in self.one])
        p["mixture"]=emit(job,d,vector(path,z.device),[self.fixed]+[r.revised for r in rooms])
        where=torch.where(active,0,-1)
        p["shared"]=emit(job,d,where,[self.fixed])
        p["pooled"]=emit(job,d,where,[self.revised])
        p["nearest"],p["prior"]=alternatives(job,self.joint.view,chosen,p["shared"])
        return torch.cat((torch.stack([p[k] for k in BASE],1),new),1),flags,head

    def after(self,d,mask):
        x,v,z=d["x"],d["v"],d["y"]
        write,meta=self.joint.after(d,mask)
        ok=None if self.score is None else self.score.masked_fill(~mask,-torch.inf).argmax(1).cpu().numpy()
        self.individual.after(x,v,z,mask,ok,self.top)
        index=int(old_room(z,self.one,len(z))[-1])
        if index<0:
            self.one.append(Room())
        self.one[index].record(x,v,z,mask)
        self.shared.add(x,mask,v)
        self.fixed=fit_readout(self.shared.x,self.shared.winner,v.shape[1])
        revised=reconstruct(self.shared,int(self.shared.dates[-1]))[0]
        self.revised=fit_readout(self.shared.x,revised,v.shape[1])
        return write,meta

    def discard_read(self):
        # Probe calls have no observations to write back. Every next call starts a new prefix.
        self.joint.view=None
        self.individual.last=None
        self.score=None
        self.top=None
