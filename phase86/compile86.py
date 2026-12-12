"""Keep historical revision inside its source. Join only the selected normal equations."""
from plan86 import EXTRA
from ablate import observe,decode
from context84 import fractions,assign
from memory84 import (Bank,fit_readout,reconstruct,Selected,vector,emit,
                      last_word,BATCH)
import torch
import numpy as np


class Room:
    def __init__(self):
        self.bank=Bank()
        self.h=None
        self.steps=0

    def record(self,x,v,z,mask):
        assert len(x)>=8
        self.bank.add(x,mask,v)
        k=v.shape[1]
        delta=torch.bincount(z,minlength=k)
        self.h=delta if self.h is None else self.h+delta
        self.theta=torch.bincount(self.bank.winner,minlength=k)
        y=reconstruct(self.bank,self.steps)[0]
        changes=0 if not self.steps else int((self.last!=y[:len(self.last)]).sum())
        self.last=y
        self.fixed=fit_readout(self.bank.x,self.bank.winner,k)
        self.revised=fit_readout(self.bank.x,y,k) if self.steps else self.fixed
        self.steps+=1
        return changes


class Compile:
    """Read-only batch view. The requested masks can only refer to prior rooms."""
    def __init__(self,rooms,d,shared):
        self.rooms=rooms
        self.data=d
        self.shared=shared
        self.k=d["v"].shape[1]
        self.weights={}
        self.latest={}
        self.solves=0
        hist=torch.stack([r.h for r in rooms]).cpu().numpy()
        self.obs=observe(d["y"].cpu().numpy(),hist)

    def joint(self,q,initial=False):
        q=int(q)
        if not q:
            return self.shared
        if (q,initial) in self.weights:
            return self.weights[q,initial]
        selection=decode(q)
        if len(selection)==1:
            r=self.rooms[selection[0]]
            w=r.fixed if initial else r.revised
        else:
            x=[]
            y=[]
            for j in selection:
                r=self.rooms[j]
                x.append(r.bank.x)
                if not initial and j not in self.latest:
                    self.latest[j]=r.last if hasattr(r,"last") else reconstruct(r.bank,r.steps-1)[0]
                y.append(r.bank.winner if initial else self.latest[j])
            w=fit_readout(torch.cat(x),torch.cat(y),self.k)
            self.solves+=1
        self.weights[q,initial]=w
        return w

    def apply(self,job,keys,initial=False):
        masks,ids=np.unique(keys,return_inverse=True)
        # Offset's negative selector always keeps the frozen word.
        weights=[self.joint(i,initial) for i in masks if i>=0]
        route=vector(ids-int(masks[0]<0),self.shared.device)
        return emit(job,self.data,route,weights),Selected(job,weights,route)

    def averaged(self,job):
        keys=self.obs["chosen"]
        bits=1<<np.arange(len(self.rooms))
        freq=self.obs["prob"]*((np.maximum(0,keys)[:,None]&bits[None])!=0)
        freq/=np.where(keys[:,None]>0,freq.sum(1,keepdims=True),1.)
        d=self.data
        x=d["x"]
        coef=torch.as_tensor(freq,device=x.device,dtype=x.dtype)
        # Sum x @ W_s using the query-specific normalized weights. No extra fitting.
        score=torch.zeros_like(d["v"])
        for j,r in enumerate(self.rooms):
            score.add_((x@r.revised)*coef[:,j:j+1])
        route=vector(keys,x.device)
        score=torch.where((route==0)[:,None],x@self.shared,score)
        words=[]
        for a,b,target in zip(d["main"].split(BATCH),d["skip"].split(BATCH),score.split(BATCH),strict=True):
            h=a.float()+b.float()
            rms=(h.square().mean(1,keepdim=True)+1.e-6).sqrt()
            edit=(target*rms-h@job.u.T)@job.b
            words.append(last_word(job,a,b,edit))
        return torch.where(route<0,d["y"],torch.cat(words))

    def distribute(self,mask):
        q=int(self.obs["chosen"][-1])
        assert q>=0
        if not q:
            return np.zeros(len(mask),np.int64)
        ids=np.array(decode(q))
        prob=self.obs["prob"][-1,ids]
        hist=torch.stack([self.rooms[j].theta for j in ids]).cpu().numpy()
        allowed=(self.data["x"]@self.joint(q)).masked_fill(~mask,-torch.inf).argmax(1)
        own=assign(prob,fractions(hist),allowed.cpu().numpy())
        dest=np.r_[0,ids+1][own]
        count=np.bincount(dest,minlength=len(self.rooms)+1)
        return np.where(count[dest]>=8,dest,0)


class Union:
    def __init__(self):
        self.rooms=[]
        self.view=None

    def before(self,job,d,shared,old):
        z=d["y"]
        if not self.rooms:
            assert not old
            return z[:,None].expand(-1,len(EXTRA)),z.new_full((len(z),3),-1),None
        self.view=v=Compile(self.rooms,d,shared)
        keys=v.obs["chosen"]
        all_rooms=np.where(keys<0,-1,(1<<len(self.rooms))-1)
        other=Compile(old,d,shared)
        alternate=other.obs["chosen"]
        out={}
        out["union"],head=v.apply(job,keys)
        out["initial"]=v.apply(job,keys,True)[0]
        out["every"]=v.apply(job,all_rooms)[0]
        out["mass"]=v.apply(job,v.obs["mass"])[0]
        out["weighted"]=v.averaged(job)
        out["oldwrite"]=other.apply(job,alternate)[0]
        flags=vector(np.stack([keys,v.obs["mass"],alternate],axis=1),z.device)
        return torch.stack([out[a] for a in EXTRA],1),flags,head

    def after(self,d,mask):
        x,v,z=d["x"],d["v"],d["y"]
        q=-1 if self.view is None else int(self.view.obs["chosen"][-1])
        decisions=0 if self.view is None else len(set(int(a) for a in self.view.obs["chosen"] if a>0))
        if q==-1:
            self.rooms.append(Room())
            ids=np.full(len(z),len(self.rooms),np.int64)
        else:
            ids=self.view.distribute(mask)
        count=np.bincount(ids,minlength=len(self.rooms)+1)
        dest=vector(ids,x.device)
        changes=0
        for j,r in enumerate(self.rooms,1):
            if count[j]:
                use=dest==j
                changes+=r.record(x[use],v[use],z[use],mask[use])
        stats=dict(n=len(self.rooms),written=count.tolist(),changes=changes,masks=decisions,
                   solves=0 if self.view is None else self.view.solves,
                   archive=sum(r.bank.footprint()+r.last.numel()*8 for r in self.rooms),
                   params=sum(r.revised.numel() for r in self.rooms))
        self.view=None
        return dest,stats
