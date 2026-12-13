"""No label feedback is visible until all current predictions have been made."""
from plan91 import K,ARMS,WAYS,partial,widen
from transfer90 import Model,Compile,vector,emit,fit_readout,alternatives
from types import SimpleNamespace
import numpy as np
import torch


def adapt(room,allowed):
    take=torch.zeros(K,device=room.last.device,dtype=torch.bool)
    take[allowed]=True
    y=torch.where(take[room.last],room.last,room.bank.winner)
    w=room.revised if torch.equal(y,room.last) else fit_readout(room.bank.x,y,K)
    return SimpleNamespace(last=y,bank=room.bank,h=room.h,revised=w,fixed=room.fixed)


class Renew(Model):
    def __init__(self):
        super().__init__()
        self.conditions={w:[] for w in WAYS}
        self.grouped=[]

    def before(self,job,d):
        z=d["y"]
        if not self.original.rooms:
            return z[:,None].expand(-1,len(ARMS)),z.new_full((len(z),2),-1),None
        self.original.view=base=Compile(self.original.rooms,d,self.shared)
        old=base.obs["chosen"]
        keys=np.asarray(partial(z.tolist(),old,self.sets)[1])
        use=vector(keys,z.device)
        pred=dict(frozen=z,original=base.apply(job,old)[0],open=base.apply(job,keys)[0],
                  initial=base.apply(job,keys,True)[0])
        pred["safe"]=Compile(self.safe,d,self.shared).apply(job,keys)[0]
        pred["shared"]=emit(job,d,torch.where(use>=0,0,-1),[self.shared])
        pred["near"]=alternatives(job,base,use,pred["shared"])[0]
        for w in WAYS:
            model=Compile(self.conditions[w],d,self.shared)
            pred[w],head=model.apply(job,keys)
        assert w=="renew"
        return torch.stack([pred[a] for a in ARMS],1),torch.stack((vector(old,z.device),use),1),head

    def after(self,d,mask):
        dest,note=super().after(d,mask)
        edits=[]
        for j,room in enumerate(self.original.rooms):
            if not note["written"][j+1]:
                continue
            labels=room.bank.dates*K+room.last
            groups=torch.bincount(labels,minlength=room.steps*K).reshape(room.steps,K).tolist()
            allow=widen(self.sets[j],groups)
            assert sum(map(sum,groups))==len(room.bank.x)
            if len(self.grouped)==j:
                self.grouped.append(None)
            self.grouped[j]=groups
            changes={}
            for w in WAYS:
                versions=self.conditions[w]
                if len(versions)==j:
                    versions.append(None)
                versions[j]=adapt(room,allow[w])
                changes[w]=int((versions[j].last!=self.safe[j].last).sum())
            sparse=[[[i,v] for i,v in enumerate(row) if v] for row in groups]
            edits.append(dict(room=j,counts=sparse,allow=allow,changes=changes))
        note.update(edits=edits,extra_params=sum(t.revised.numel() for t in self.conditions["renew"]))
        return dest,note
