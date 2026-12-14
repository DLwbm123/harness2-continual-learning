"""Time-local inputs, lagged evidence and summary-only teaching rules."""
from pathlib import Path
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
WIDTH = 16

NTEST=(32,32,32,32,32,24,24,16)


def sigmoid(x):
    return 1./(1.+np.exp(-np.clip(x.astype(float),-40,40)))


def risk(mass):
    assert np.allclose(mass.sum(-1),1.) and (mass>=0).all()
    return np.cumsum(mass[...,::-1],-1)[...,::-1]


class Block:
    def __init__(self, ids, rows, state, logits, ask, gt):
        self.rr = rr = rows[ids]
        self.x = torch.as_tensor(state[ids],device="cuda",dtype=torch.float64)
        self.short, self.long, self.review = [sigmoid(a[ids]) for a in logits]
        self.q = (self.long+self.review)*.5
        self.group = (8*(rr[:,3]>0)+4*(self.short>=.5)+2*(self.long>=.5)+(self.review>=.5)).astype(int)
        assert self.group.min()>=0 and self.group.max()<WIDTH
        assert len(np.unique(rr[:,2]))==(NTEST[rr[0,1]] if rr[0,2]>=24 else 8)
        if rr[0,2]>=24:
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
        self.question=question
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
        return x[...,self.back,self.turn]

    def evidence(self,supervised):
        """Aggregate per historical dialogue, both raw and reliable."""
        assert self.rr[:,2].min()==8 and self.rr[:,2].max()==15
        mass=self.truth if supervised else self.backward
        assert mass is not None
        raw_w=self.flat(risk(mass))
        raw_target=self.flat(mass)
        if supervised:
            w,target=raw_w,raw_target
        else:
            end=self.observed.sum(1)-1
            bound=np.zeros_like(end)
            np.maximum.at(bound,self.back,np.where(self.question>=.8,self.turn,0))
            assert (bound<=end).all()
            known_positive=(bound[self.back]==end[self.back])&(self.turn==end[self.back])
            known_negative=self.turn<bound[self.back]
            w=(known_positive|known_negative).astype(float)
            target=known_positive.astype(float)
            assert (known_positive&known_negative).sum()==0
        bins=(self.rr[:,2]-8)*WIDTH+self.group
        def summarize(y,t):
            return np.stack([np.bincount(bins,v,minlength=8*WIDTH).reshape(8,WIDTH)
                             for v in (y-t*self.q,t)],axis=1)
        return np.stack([summarize(raw_target,raw_w),summarize(target,w)])

    def targets(self,delta,mode):
        """Compute each teacher's first-provision distribution on the same batch."""
        assert self.rr[:,2].max()<16 and delta.ndim==2 and delta.shape[1]==16
        q=(self.q[None,:]+delta[:,self.group]).clip(.01,.99)
        p=q[:,self.index]*self.observed
        f=p*np.concatenate((np.ones_like(p[:,:,:1]),np.cumprod(1.-p[:,:,:-1],2)),2)
        joint=np.sqrt(f*self.backward[:,:8])
        mass=np.concatenate((joint/joint.sum(2,keepdims=True),np.zeros_like(joint[:,:,:1])),2)
        return .5*(mass+self.truth) if mode=="G" else mass

    def training(self,mass):
        # With risk w and event mass m, weighted regression uses sqrt(w) X and m / sqrt(w).
        alive=self.flat(risk(mass))
        wt=np.sqrt(alive)
        y=np.divide(self.flat(mass),wt,out=np.zeros_like(wt),where=wt>0)
        assert np.all((y>=0)&(y<=wt+1.e-10))
        return np.stack([wt,y],axis=1)

    def prepare_probe(self,supervised):
        assert self.rr[:,2].min()==16 and self.rr[:,2].max()==23
        end=self.observed.sum(1)-1
        if supervised:
            hit=self.truth.argmax(1)
            y=hit[self.back]<=self.turn
            mask=np.ones(len(self.turn),dtype=bool)
        else:
            y=self.turn==end[self.back]
            mask=y.copy()
            i=(self.question>=.8)&(self.turn>0)
            mask[self.index[self.back[i],self.turn[i]-1]]=True
        count=np.bincount(self.rr[:,2]-16,weights=mask,minlength=8)
        assert (count>0).all()
        self.covered=int(mask.sum())
        self.probe_y=y.astype(float)
        self.probe_weight=mask/count[self.rr[:,2]-16]/8
        assert np.isclose(self.probe_weight.sum(),1.)

    def score(self,p):
        # Column 0 is the ordinary prefix, other columns are shadow interventions.
        cdf=1-np.cumprod(1-p.clip(0.,1.)[self.index],axis=1)
        vals=cdf[self.back,self.turn]
        out=-(((vals-self.probe_y[:,None])**2)*self.probe_weight[:,None]).sum(0)
        return out[1:]-out[0]


def correction(summary):
    return summary[...,0,:]/(summary[...,1,:]+4.)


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
        assert np.array_equal(idx,rows[rows[:,2]<24,:6])
        assert event.dtype==bool and idx[:,2].max()==23
    groups=[]
    for c in range(2):
        tasks=[]
        for k in range(8):
            parts=[]
            for left,right in ((0,8),(8,16),(16,24),(24,24+NTEST[k])):
                gt=None
                def select(a):
                    return (a[:,0]==c)&(a[:,1]==k)&(a[:,2]>=left)&(a[:,2]<right)
                if with_gt and right<=24:
                    take=select(idx)
                    gt=(idx[take],event[take])
                ids=np.flatnonzero(select(rows))
                parts.append(Block(ids,rows,x,(short,long,review),ask,gt))
            tasks.append(parts)
        groups.append(tasks)
    return groups
