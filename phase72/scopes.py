"""The read-time choice uses the frozen codes so far. Writes are delayed until batch close."""
from config import stage,ARMS
from evidence import counts,find,install
import sys
import torch
sys.path.insert(0,str(stage(64)))
from transfer import Bank,fit,code,reconstruct,support,cached_block


class Workspace:
    def __init__(self):
        self.bank=Bank()
        self.hist=None
        self.version=0

    def record(self,x,v,raw,mask):
        self.hist=counts(raw) if self.hist is None else self.hist+counts(raw)
        self.bank.add(x,mask,v)
        self.fixed=fit(self.bank.x,code(self.bank.winner))
        y=reconstruct(self.bank,self.version)[0]
        changed=0
        if self.version:
            changed=int((self.last!=y[:len(self.last)]).sum())
        self.last=y
        self.revised=fit(self.bank.x,code(y)) if self.version else self.fixed
        self.version+=1
        return changed


def roster(work):
    return torch.stack([a.hist for a in work]) if work else None


def call(x,raw,which,weights):
    pred=raw.clone()
    for i,w in enumerate(weights):
        use=torch.where(which==i)[0]
        if len(use):
            pred[use]=(x[use]@w).argmax(1)
    return pred


class Loop:
    def __init__(self):
        self.rooms=[]
        self.singletons=[]
        self.bank=Bank()

    def before(self,x,v,raw):
        if not self.rooms:
            return torch.cat([raw[:,None].expand(-1,len(ARMS)),raw.new_full((len(raw),4),-1)],1)
        h=roster(self.rooms)
        gated,best=find(raw,h)
        once=find(raw,h,1)[0]
        separate=find(raw,roster(self.singletons))[0]
        fixed=[a.fixed for a in self.rooms]
        revised=[a.revised for a in self.rooms]
        full=(x@self.w).argmax(1)
        eligible=self.active[raw]
        scope=call(x,raw,gated,revised)
        out=dict(frozen=raw,vote=self.bank.infer(x,v)[0],
                 frequent=torch.where(eligible,full,raw),shared=torch.where(gated>=0,full,raw),
                 anchor=call(x,raw,gated,fixed),always=call(x,raw,best,revised),scope=scope,
                 single=call(x,raw,once,revised),separate=call(x,raw,separate,[a.fixed for a in self.singletons]))
        out["global"]=full
        return torch.stack([*(out[a] for a in ARMS),gated,best,once,separate],1)

    def after(self,x,v,raw,mask):
        j=install(raw,roster(self.rooms))
        if j==len(self.rooms):
            self.rooms.append(Workspace())
        changed=self.rooms[j].record(x,v,raw,mask)
        solo=Workspace()
        solo.record(x,v,raw,mask)
        self.singletons.append(solo)
        self.bank.add(x,mask,v)
        self.w=fit(self.bank.x,code(self.bank.winner))
        h=roster(self.singletons)
        self.active=(h*77>h.sum(1,keepdim=True)).any(0)
        return dict(room=j,count=len(self.rooms),changed=changed,
                    observed=int(self.active.sum()),archive=sum(s.bank.footprint() for s in self.rooms),
                    params=self.w.numel()*len(self.rooms),hist_bytes=len(self.rooms)*77*8)


def cache(device):
    saved={k:[] for k in ("x","v","y")}
    for t in range(7):
        batch=cached_block(stage(60),t,device)
        for k in saved:
            saved[k].append(batch[k])
    return tuple(torch.cat(saved[k]) for k in saved)
