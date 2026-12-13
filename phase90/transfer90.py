"""Keep credit for storage identical. The alternative reader only changes unsupported targets."""
from rules90 import ARMS,scope,partial,K
from read87 import alternatives
from memory84 import Bank,fit_readout,emit,vector
from compile86 import Union,Compile
from ablate import decode
from types import SimpleNamespace
import torch
import numpy as np


def protect(rooms):
    support=[]
    out=[]
    counts=[]
    stats=[]
    for room in rooms:
        hist=room.theta.tolist()
        assert sum(hist)==len(room.bank.x)
        counts.append(hist)
        ids=scope(hist)
        support.append(ids)
        allow=torch.zeros(K,device=room.last.device,dtype=torch.bool)
        allow[ids]=True
        y=torch.where(allow[room.last],room.last,room.bank.winner)
        changed=int((y!=room.last).sum())
        proposals=int((room.last!=room.bank.winner).sum())
        stats.append([proposals,changed])
        w=fit_readout(room.bank.x,y,K) if changed else room.revised
        out.append(SimpleNamespace(bank=room.bank,last=y,h=room.h,revised=w,fixed=room.fixed))
    return support,out,counts,stats


class Model:
    def __init__(self):
        self.original=Union()
        self.archive=Bank()
        self.sets=[]
        self.safe=[]
        self.shared=None

    def before(self,job,d):
        z=d["y"]
        if not self.original.rooms:
            return z[:,None].expand(-1,len(ARMS)),z.new_full((len(z),3),-1),None
        device=z.device
        self.original.view=base=Compile(self.original.rooms,d,self.shared)
        new=Compile(self.safe,d,self.shared)
        old=base.obs["chosen"]
        direct,taken=partial(z.tolist(),old,self.sets)
        picked=np.asarray(taken)
        eager=np.asarray(direct)
        where=vector(picked,device)
        flags=torch.stack((vector(old,device),vector(eager,device),where),1)
        out=dict(frozen=z)
        out["original"]=base.apply(job,old)[0]
        out["initial"]=base.apply(job,old,True)[0]
        out["slow"]=new.apply(job,old)[0]
        out["fast"]=base.apply(job,picked)[0]
        out["instant"]=new.apply(job,eager)[0]
        out["shared"]=emit(job,d,torch.where(where>=0,0,-1),[self.shared])
        out["nearest"]=alternatives(job,base,where,out["shared"])[0]
        out["both"],head=new.apply(job,picked)
        fallback=base.apply(job,picked,True)[0]
        out["fallback"]=out["fast"].clone()
        for tag in np.unique(picked):
            if tag>0:
                allowed=torch.zeros(K,device=device,dtype=torch.bool)
                for owner in decode(tag):
                    allowed[self.sets[owner]]=True
                reject=(where==int(tag))&~allowed[out["fast"]]
                out["fallback"][reject]=fallback[reject]
        return torch.stack([out[a] for a in ARMS],1),flags,head

    def after(self,d,mask):
        write,state=self.original.after(d,mask)
        self.archive.add(d["x"],mask,d["v"])
        self.shared=fit_readout(self.archive.x,self.archive.winner,K)
        self.sets,self.safe,counts,stats=protect(self.original.rooms)
        state.update(support=self.sets,counts=counts,proposals=stats)
        return write,state
