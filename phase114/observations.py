"""Convert frozen forward records to support, delayed probes and inference-only queries.

No reference states, old label-derived groupings, test answers or rewards are inputs.
"""
from pathlib import Path
import json
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIRECT = ()
ALL = (-1,)


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z.astype(float),-40.,40.)))


def softmax(z):
    p=np.exp(z-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)


def tensor(x,device):
    return torch.as_tensor(x,dtype=torch.float64,device=device)


class Readouts:
    """A mask is set by the learner, the cache only reuses exact subset solves."""
    def __init__(self,tasks,device):
        self.device=device
        self.tasks=tasks
        self.cache={}
        self.eye=.01*torch.eye(2048,device=device,dtype=torch.float64)
        self.exposure={}
        self.solves=0
        for i,t in enumerate(tasks):
            t.bank=self
            t.bit=1<<i

    def fit(self,mask):
        if not mask:
            return None
        if mask in self.cache:
            return self.cache[mask]
        ids=[i for i,t in enumerate(self.tasks) if mask&t.bit]
        assert mask==sum(1<<i for i in ids)
        if self.tasks[0].kind=="exam":
            # At most 320 rows in the medical task stream.
            x=torch.cat([self.tasks[i].support_x for i in ids])
            y=torch.cat([self.tasks[i].targets for i in ids])
            a=x@x.T
            a.diagonal().add_(.01)
            w=x.T@torch.cholesky_solve(y,torch.linalg.cholesky(a))
        else:
            gram=self.eye.clone()
            rhs=gram.new_zeros(2048,1)
            for i in ids:
                if i not in self.exposure:
                    t=self.tasks[i]
                    x=t.support_x
                    weighted=x.T*t.risk
                    self.exposure[i]=(weighted@x,weighted@t.targets)
                g,b=self.exposure[i]
                gram+=g
                rhs+=b
            w=torch.cholesky_solve(rhs,torch.linalg.cholesky(gram))
        assert torch.isfinite(w).all()
        self.cache[mask]=w
        self.solves+=1
        return w

    def release(self):
        self.exposure.clear()
        self.cache.clear()
        for t in self.tasks:
            t.bank=None
            t.pred.clear()


class DialogPacket:
    def __init__(self,idx,rows,x,margin,short,long,full,asked,device):
        rr=rows[idx]
        self.ids=idx
        self.x=tensor(x[idx],device)
        self.base=short[idx]
        self.prob=sigmoid(margin[idx])
        self.long=full[idx]
        self.cols=rr[:,5].astype(int)*100+rr[:,4]
        self.n=int(rr[-1,2]-rr[0,2]+1)
        self.cases=rr[:,2]-rr[0,2]
        self.turn=rr[:,3]
        if self.n==48:
            # No evaluation response is used as an outcome.
            assert (rr[:,6]<0).all()
            return
        assert self.n in (32,16)
        pair=np.stack((self.cases,rr[:,4]),1)
        _,self.links,self.back=np.unique(pair,axis=0,return_index=True,return_inverse=True)
        self.back=self.back.reshape(-1)
        self.case_for_field=self.cases[self.links]
        self.field=self.cols[self.links]
        index=np.full((len(self.links),8),-1,dtype=int)
        index[self.back,self.turn]=np.arange(len(idx))
        ok=index>=0
        assert ok[:,0].all() and ok.sum()==len(idx)
        r=np.ones(len(idx))
        after=rr[:,6]>=0
        assert np.array_equal(after,self.turn>0)
        r[after]=sigmoid(asked[rr[after,6]]).clip(.01,.99)
        b=r[index]*ok
        b=b*np.column_stack((np.cumprod(1.-b[:,1:][:,::-1],1)[:,::-1],np.ones(len(b))))
        assert np.allclose(b.sum(1),1.)
        self.b=np.column_stack((b,np.zeros(len(b))))
        if self.n==32:
            p=sigmoid(long[idx]).clip(.01,.99)[index]*ok
            f=p*np.column_stack((np.ones(len(p)),np.cumprod(1.-p[:,:-1],1)))
            mass=np.sqrt(f*b)
            mass/=mass.sum(1,keepdims=True)
            alive=np.cumsum(mass[:,::-1],1)[:,::-1]
            self.risk=tensor(alive[self.back,self.turn],device)
            self.targets=tensor(mass[self.back,self.turn],device)[:,None]/self.risk[:,None].clamp_min(1.e-30)

    def field_value(self,pred):
        # The dialog ends after the actual logged request, never chosen by a branch.
        hit=np.full(len(self.links),8,dtype=int)
        np.minimum.at(hit,self.back,np.where(pred,self.turn,8))
        return self.b[np.arange(len(hit)),hit]

    def feedback(self,pred):
        out=np.ones(self.n)
        np.multiply.at(out,self.case_for_field,self.field_value(pred))
        return out


class DialogTask:
    kind="dialog"
    def __init__(self,support,probe,test):
        self.packets=[support,probe,test]
        self.support_x=support.x
        self.targets=support.targets
        self.risk=support.risk
        self.pred={}
        self.hrules={}

    def direct(self,mask,split):
        if (mask,split) not in self.pred:
            part=self.packets[split]
            if mask:
                p=(part.x@self.bank.fit(mask))[:,0].cpu().numpy()
                y=p>=.5
            else:
                p,y=part.prob,part.base
            self.pred[mask,split]=(y,np.abs(p-.5)<=.2)
        return self.pred[mask,split]

    def propose_h(self,mask):
        # Pick one executable branch by (operation, field), using the 32 support cases.
        if mask not in self.hrules:
            packet=self.packets[0]
            direct,check=self.direct(mask,0)
            strategies=[packet.long,np.where(check,packet.long,direct),direct]
            gains=np.array([packet.field_value(pred) for pred in strategies])
            policy=[]
            for key in np.unique(packet.field):
                act=gains[:,packet.field==key].sum(1).argmax()
                policy.append((int(key),int(act)))
            self.hrules[mask]=tuple(policy)
        return self.hrules[mask]

    def output(self,mask,policy,split):
        part=self.packets[split]
        if policy==ALL:
            return part.long
        direct,check=self.direct(mask,split)
        if policy==DIRECT:
            return direct
        modes=dict(policy)
        c=np.array([modes.get(k,0) for k in part.cols])
        return np.where((c==0)|((c==1)&check),part.long,direct)

    def feedback(self,pred):
        return self.packets[1].feedback(pred)


def dialogs(src,device):
    info=json.loads((src/"complete.json").read_text())
    data=[[],[],[]]
    with np.load(src/"index.npz",allow_pickle=False) as f:
        rows=f["rows"]
    for meta in info["parts"]:
        k,i=meta["k"],meta["i"]
        with np.load(src/f"part{k}_{i:05d}.npz",allow_pickle=False) as f:
            assert json.loads(str(f["meta"]))==meta
            data[k].append([f["margin"],f["yes"]]+([f["x"]] if k==0 else []))
    (short,y,x),(long,z),(ask,_)=([np.concatenate(c) for c in zip(*v,strict=True)] for v in data)
    assert len(x)==len(long)==len(rows) and len(ask)==(rows[:,6]>=0).sum()
    assert np.isfinite(x).all() and np.allclose((x*x).sum(1),1.,atol=.0001)
    groups=[]
    evidence=[]
    for r,count in enumerate([12,11]):
        tasks=[]
        for j in range(count):
            parts=[]
            for lo,hi in ((0,32),(32,48),(48,96)):
                idx=np.flatnonzero((rows[:,0]==r)&(rows[:,1]==j)&(rows[:,2]>=lo)&(rows[:,2]<hi))
                parts.append(DialogPacket(idx,rows,x,short,y,long,z,ask,device))
            tasks.append(DialogTask(*parts))
            evidence.append(rows[parts[2].ids,:5])
        groups.append(tasks)
    return groups,np.concatenate(evidence)


class ExamTask:
    kind="exam"
    def __init__(self,parts,bundle,device):
        x,z,actual,blind=bundle
        self.x=[tensor(x[idx],device) for idx in parts]
        self.z=[z[idx].astype(float) for idx in parts]
        self.actual=[actual[idx] for idx in parts]
        self.blind=blind[parts[1]]
        assert (self.blind>=0).all() and (blind[parts[0]]<0).all() and (blind[parts[2]]<0).all()
        self.support_x=self.x[0]
        value=self.z[0][:,1:,:].mean(1)-self.z[0][:,0,:]
        self.targets=tensor(value-value.mean(1,keepdims=True),device)
        centered=self.z[0]-self.z[0].mean(2,keepdims=True)
        bias=np.mean([np.roll(centered[:,k,:],-k,axis=1).mean(0) for k in range(4)],axis=0)
        self.bias=np.stack([np.roll(bias,k) for k in range(4)])
        self.pred={}
        self.indices=parts[2]

    def propose_h(self,mask):
        return (1,)

    def output(self,mask,policy,split):
        if (mask,policy,split) in self.pred:
            return self.pred[mask,policy,split]
        z=self.z[split].copy()
        if mask:
            z[:,0,:]+=(self.x[split]@self.bank.fit(mask)).cpu().numpy()
        if policy==DIRECT:
            pred=z[:,0,:].argmax(1) if mask else self.actual[split]
        else:
            if policy!=ALL:
                z-=self.bias
            pred=softmax(z).mean(1).argmax(1)
        self.pred[mask,policy,split]=pred
        return pred

    def feedback(self,pred):
        return (pred==self.blind).astype(float)


def exams(src,device):
    info=json.loads((src/"complete.json").read_text())
    n=5824
    x=np.full((n,2048),np.nan,dtype=np.float32)
    z=np.full((n,4,4),np.nan,dtype=np.float32)
    y=np.full(n,-1,dtype=int)
    blind=y.copy()
    for meta in info["parts"]:
        k,i=meta["k"],meta["start"]
        with np.load(src/f"batch{k}_{i:05d}.npz",allow_pickle=False) as f:
            assert json.loads(str(f["meta"]))==meta
            ix=f["ix"]
            if k==4:
                blind[ix]=f["decision"]
            else:
                z[ix,k]=f["score"]
                if k==0:
                    x[ix]=f["x"]
                    y[ix]=f["decision"]
    assert np.isfinite(x).all() and np.isfinite(z).all() and y.min()>=0
    assert (blind>=0).sum()==1536
    groups=[]
    for r in range(8):
        tasks=[]
        for j in range(4):
            first=4*48+1408*j
            start=first+128*r
            test=np.r_[first+1024:first+1408,j*48:(j+1)*48]
            tasks.append(ExamTask([np.arange(start,start+80),np.arange(start+80,start+128),test],
                                  (x,z,y,blind),device))
        groups.append(tasks)
    return groups
