"""Parallel filtering across reselection speeds. No target, receipt or position is an input."""
from plan88 import STEPS,FIXED,COVER
from ablate import observe
from context84 import fractions
import numpy as np


def keep(p):
    p=p.round(11)
    order=np.argsort(-p,axis=1,kind="stable")
    v=np.take_along_axis(p,order,axis=1)
    where=np.argmax(v.cumsum(1)>=COVER,axis=1)
    threshold=np.minimum(v[:,0]/9.,v[np.arange(len(v)),where])
    return (p>=threshold[:,None])@(1<<np.arange(p.shape[1]))


def infer(raw,history,speeds=STEPS):
    emission=fractions(history)
    m=len(history)
    h=np.array(speeds)[:,None]
    state=np.full((len(h),m),1./(m*len(h)))
    before=np.empty((len(raw),m))
    after=np.empty_like(before)
    hazard=np.empty(len(raw))
    for i,z in enumerate(raw):
        pred=(1-h)*state+h*state.sum(1,keepdims=True)/m
        before[i]=pred.sum(0)
        state=pred*emission[:,z][None]
        state/=state.sum()
        after[i]=state.sum(0)
        hazard[i]=(state*h).sum()
    assert np.allclose(after.sum(1),1.) and np.allclose(before.sum(1),1.)
    return keep(before),keep(after),1<<after.round(11).argmax(1),hazard


def generate(raw,history,full):
    pre,post,j,h=infer(raw,history)
    a,b,_,_=infer(raw,history,(FIXED,))
    rolling=np.concatenate([observe(raw[i:i+32],history)["chosen"] for i in range(0,len(raw),32)])
    return dict(history=full,reset=rolling,one=j,prior=pre,posterior=post,fixed=a|b,adaptive=pre|post),h
