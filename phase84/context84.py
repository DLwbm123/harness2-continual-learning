"""Sequential prediction under a stream of old sources or a new source."""
import math
import numpy as np
from plan84 import THRESHOLD


def fractions(histogram):
    h=np.asarray(histogram,dtype=np.float64)+.5
    return h/h.sum(1,keepdims=True)


def observe(sequence,p):
    n=len(sequence)
    m,k=p.shape
    count=np.full(m,1./m)
    base=np.full(k,.5)
    proportion=np.empty((n,m))
    evidence=np.empty(n)
    logodds=0.
    for j,z in enumerate(sequence):
        prior=count/(j+1.)
        vote=prior*p[:,z]
        marginal=vote.sum()
        logodds+=math.log(marginal)-math.log(base[z]/(j+.5*k))
        proportion[j]=prior
        evidence[j]=logodds
        count+=vote/marginal
        base[z]+=1.
    assert np.allclose(proportion.sum(1),1.) and abs(count.sum()-n-1)<1.e-7
    return proportion,evidence>=math.log(9.),count/(n+1.),logodds


def assign(prior,theta,keys):
    raw=prior*theta[:,keys].T
    winner=raw.argmax(1)
    prob=raw[np.arange(len(keys)),winner]/raw.sum(1)
    # -1 means frozen, 0 means no local owner, 1..m are stable room identifiers.
    return np.where(prob>=THRESHOLD,winner+1,0)


def read(raw,top,frozen,anchored):
    p=fractions(frozen)
    theta=fractions(anchored)
    pi,active,final,odds=observe(raw,p)
    selected=assign(pi,theta,top)
    best=pi.argmax(1)+1
    return np.where(active,selected,-1),np.where(active,best,-1),final,odds


def writing(mode,proportion,anchored,compatible,raw):
    if mode=="unsplit":
        return np.full(len(raw),proportion.argmax()+1,dtype=np.int64)
    selected=assign(proportion, fractions(anchored), raw if mode=="unmasked" else compatible)
    for u in np.unique(selected):
        if np.sum(selected==u)<8:
            selected[selected==u]=0
    return selected
