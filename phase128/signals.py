"""Time-local inputs, lagged evidence and summary-only teaching rules."""
from pathlib import Path
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WIDTH = 16
# A prespecified rearrangement of the cells with the same vector norm.
PERM = np.random.default_rng(128).permutation(WIDTH)


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x.astype(float),-40,40)))


def risk(mass):
    assert np.allclose(mass.sum(1),1.) and (mass>=0).all()
    return np.cumsum(mass[:,::-1],1)[:,::-1]


class Block:
    def __init__(self, ids, rows, state, logits, ask, gt):
        self.rr = rr = rows[ids]
        self.x = torch.as_tensor(state[ids],device="cuda",dtype=torch.float64)
        self.short, self.long, self.review = [sigmoid(a[ids]) for a in logits]
        self.q = (self.long+self.review)*.5
        self.group = (8*(rr[:,3]>0)+4*(self.short>=.5)+2*(self.long>=.5)+(self.review>=.5)).astype(int)
        assert self.group.min()>=0 and self.group.max()<WIDTH
        assert len(np.unique(rr[:,2]))==(32 if rr[0,2]>=16 else 8)
        if rr[0,2]>=16:
            assert (rr[:,6]<0).all() and gt is None
            return
        _,back = np.unique(rr[:,[2,4]],axis=0,return_inverse=True)
        self.back = back.reshape(-1)
        self.turn = rr[:,3]
        self.index = lookup = np.full((int(self.back.max())+1,8),-1,dtype=int)
        lookup[self.back,self.turn] = np.arange(len(rr))
        self.observed = present = lookup>=0
        assert present[:,0].all() and present.sum()==len(rr)
        assert ((rr[:,6]>=0)==(self.turn>0)).all()
        question = np.ones(len(rr))
        late = self.turn>0
        question[late] = sigmoid(ask[rr[late,6]]).clip(.01,.99)
        b=question[lookup]*present
        b*=np.column_stack((np.cumprod(1.-b[:,1:][:,::-1],1)[:,::-1],np.ones(len(b))))
        self.backward = np.column_stack((b,np.zeros(len(b))))
        self.truth = None
        if gt is not None:
            idx,events=gt
            assert np.array_equal(idx,rr[:,:6]) and events.shape==(len(rr),)
            first=np.full(len(lookup),8,dtype=int)
            np.minimum.at(first,self.back,np.where(events,self.turn,8))
            assert int(events.sum())==int(np.sum(first<8))
            self.truth=np.eye(9)[first]

    def flat(self,x):
        return x[self.back,self.turn]

    def evidence(self,supervised):
        # Only the eight past archive dialogues enter this summary.
        assert self.rr[:,2].min()==8 and self.rr[:,2].max()==15
        y=self.truth if supervised else self.backward
        weights=self.flat(risk(y))
        errors=self.flat(y)-weights*self.q
        return np.stack([np.bincount(self.group,a,minlength=WIDTH) for a in (errors,weights)])

    def targets(self,delta,mode):
        assert self.rr[:,2].min()==0 and self.rr[:,2].max()==7
        if mode=="pure":
            return self.truth
        q=(self.q+delta[self.group]).clip(.01,.99)
        p=q[self.index]*self.observed
        f=p*np.column_stack((np.ones(len(p)),np.cumprod(1.-p[:,:-1],1)))
        joint=np.sqrt(f*self.backward[:,:8])
        mass=np.column_stack((joint/joint.sum(1,keepdims=True),np.zeros(len(p))))
        return .5*(mass+self.truth) if mode=="G" else mass

    def student(self,mass):
        w=self.flat(risk(mass))
        target=np.divide(self.flat(mass),w,out=np.zeros_like(w),where=w>0)
        assert target.min()>=0 and target.max()<=1.+1.e-10
        sw=torch.as_tensor(np.sqrt(w)[:,None],device=self.x.device,dtype=self.x.dtype)
        y=torch.as_tensor(target[:,None],device=self.x.device,dtype=self.x.dtype)
        return torch.cat((self.x*sw,y*sw),1)


def make_rules(history):
    # Every argument is a pair of aggregate 16-vectors, never held-out labels or training text.
    if not history:
        return np.zeros((6,WIDTH))
    a=np.stack(history)
    err,weight=a.sum(0)
    table=err/(weight+4.)
    direct=a[:,0]/(a[:,1]+4.)
    # Average estimated squared-error reduction on past tasks excluding the source.
    gains=(2*direct@a[:,0].T-(direct**2)@a[:,1].T)/a[:,1].sum(1)[None,:]
    np.fill_diagonal(gains,0.)
    retained=direct[gains.sum(1).argmax()]
    constant=np.full(WIDTH,err.sum()/(weight.sum()+4.))
    return np.stack((np.zeros(WIDTH),table,direct[-1],retained,constant,table[PERM]))


def load(folder,with_gt):
    info=json.loads((folder/"complete.json").read_text())
    with np.load(folder/"index.npz",allow_pickle=False) as z:
        rows=z["rows"]
    values=[[] for _ in range(4)]
    features=[]
    for meta in info["parts"]:
        k=meta["k"]
        with np.load(folder/f"part{k}_{meta['i']:05d}.npz",allow_pickle=False) as z:
            assert json.loads(str(z["meta"]))==meta
            values[k].append(z["margin"])
            if not k:
                features.append(z["x"])
    short,long,ask,review=[np.concatenate(v) for v in values]
    x=np.concatenate(features)
    assert len(x)==len(short)==len(long)==len(review)==len(rows)
    assert np.isfinite(x).all() and all(np.isfinite(w).all() for w in (short,long,ask,review))
    assert np.allclose((x*x).sum(1),1.,atol=.0001)
    assert np.array_equal(rows[rows[:,6]>=0,6],np.arange(len(ask)))
    if with_gt:
        with np.load(ROOT/"events.npz",allow_pickle=False) as z:
            idx,event=z["rows"],z["events"]
        assert np.array_equal(idx,rows[rows[:,2]<16,:6])
        assert event.dtype==bool and idx[:,2].max()==15
    groups=[]
    for c in range(2):
        tasks=[]
        for k in range(8):
            parts=[]
            for left,right in ((0,8),(8,16),(16,48)):
                gt=None
                def select(a):
                    return (a[:,0]==c)&(a[:,1]==k)&(a[:,2]>=left)&(a[:,2]<right)
                if with_gt and right<=16:
                    take=select(idx)
                    gt=(idx[take],event[take])
                ids=np.flatnonzero(select(rows))
                parts.append(Block(ids,rows,x,(short,long,review),ask,gt))
            tasks.append(parts)
        groups.append(tasks)
    return groups
