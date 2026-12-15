"""Isolation of the historical material using a common and matched training stream."""
import sys
import torch
import numpy as np
import stream
from runner import m,tr,extend,ROOT,prior

RAW=['O','P','F','Z','H']+[k+s for k in ('R1','R2','G','U') for s in ('F','Z','H')]
CORR=[('Hc',4,4),('Pc',1,4)]


def load(cache):
    with np.load(ROOT/'trial211'/'assign.npz') as f:
        assignments,stats=f['trace'],f['stats']
    idx,z=extend(cache,211,'matched')
    assert (cache.rr[idx,0]==-11).all()
    assignments[:,4]=idx[assignments[:,4]]
    return assignments,stats


def representative(count,info):
    return count>0 and info['matched'][1]==1


def material(plan,items,n):
    assert np.isclose((1./items[:,6]).sum(),n)
    i,p,w=plan
    return np.r_[i,items[:,4]],torch.cat([p,prior.tensor(items[:,5])]),torch.cat(
            [w*.75,prior.tensor(.25/items[:,6]/n)])


def branch(cache,bank,c,j,state,step,current,get_saved,probes,axis):
    table,stats=bank
    info=dict(matched=stats[c,j])
    teacher,n=get_saved()
    assert n==stats[c,j,0]
    plain5=step(state,4)
    plain=step(plain5,5)
    if not n:
        return [plain]*(len(RAW)-1),plain5,n,info
    rows=table[(table[:,0]==c)&(table[:,1]==j)]
    models=[plain]
    memo={}
    for kind in range(5):
        items=rows[rows[:,2]==kind]
        if not len(items):
            assert kind in (1,2) and not stats[c,j,1]
            models.extend([plain]*3)
            continue
        lesson=material(current(4),items,n)
        if kind==0:
            assert torch.equal(lesson[1],teacher[1]) and torch.equal(lesson[2],teacher[2])
            lesson=teacher
        key=(tuple(lesson[0][len(current(4)[0]):]),tuple(items[:,5]),tuple(items[:,6]))
        if key not in memo:
            f=step(step(state,4,lesson),5)
            z=step(step(state,4,stream.neutral(lesson,current(4))),5)
            memo[key]=f,z,stream.center(plain,f,z)
        models.extend(memo[key])
    return models,plain5,n,info


if __name__=='__main__':
    stream.main(sys.modules[__name__],210)
