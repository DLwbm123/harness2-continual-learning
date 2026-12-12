"""One online log score for the old mixture and one for each exclusion."""
from plan86 import COVER
from context84 import fractions
import numpy as np
import math


def observe(raw,hist):
    p=fractions(hist)
    m,k=p.shape
    assert 0<m<60
    keep=np.ones((1+m,m),np.float64)
    if m>1:
        keep[1:]-=np.eye(m)
    counts=keep/keep.sum(1,keepdims=True)
    scores=np.zeros(1+m)
    base=np.full(k,.5)
    switch=math.log(9.)
    critical=math.log(9*m)
    proportions=np.empty((len(raw),m))
    odds=np.empty(len(raw))
    essential=np.empty((len(raw),m),bool)
    for j,z in enumerate(raw):
        ballot=(counts/(j+1.))*p[:,z][None]
        marginal=ballot.sum(1)
        scores+=np.log(marginal)-math.log(base[z]/(j+.5*k))
        counts+=ballot/marginal[:,None]
        base[z]+=1.
        proportions[j]=counts[0]/(j+2.)
        odds[j]=scores[0]
        essential[j]=(scores[0]-scores[1:])>=critical if m>1 else True
    assert np.allclose(proportions.sum(1),1.) and np.allclose(counts.sum(1),1+len(raw))
    ok=odds>=switch
    sufficient=(proportions*essential).sum(1)>=COVER
    bits=1<<np.arange(m)
    chosen=np.where(ok,np.where(sufficient,essential@bits,0),-1)
    order=np.argsort(-proportions,axis=1,kind="stable")
    totals=np.take_along_axis(proportions,order,axis=1).cumsum(1)
    mass=(bits[order]*np.pad(totals[:,:-1]<COVER,((0,0),(1,0)),constant_values=True)).sum(1)
    return dict(prob=proportions,odds=odds,chosen=chosen,mass=np.where(ok,mass,-1))


def decode(selection):
    val=int(selection)
    assert val>=0
    return [i for i in range(val.bit_length()) if val&(1<<i)]
