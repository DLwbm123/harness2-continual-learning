"""Audit counterfactuals against the original path, then score locally."""
from private import (job,output,PRIOR,PUB,oldpos,transferpos,truths,segments,
                     diagnostics,evalflags,OLD)
import numpy as np


def task_brier(q,y):
    out=[]
    a=0
    for task in y:
        b=a+sum(v.size for v in task)
        out.append(diagnostics(q[...,a:b],task)[...,7]/(b-a))
        a=b
    assert a==q.shape[-1]
    return np.stack(out,-1)


def main():
    assert job(155)['diagnostic']
    new=segments(PRIOR)
    old=truths()
    n=len(transferpos())
    out=[]
    for c in range(2):
        z=output(155,c)
        j=z['j']
        with np.load(PRIOR/'151'/f'out{c}.npz') as prev:
            order=prev['order'][j]
            assert np.array_equal(j,np.flatnonzero(prev['counts'][:,0]))
            assert np.array_equal(z['keep'],prev['keep'][j,0])
            assert np.allclose(z['diag'],prev['diag'][j,0],atol=1.e-7)
            nat=z['native']
            assert np.array_equal(nat[0]>0,np.c_[prev['transfer'][0],prev['final'][0]])
            assert (z['ideal_mismatch']==0).all()
            def unpack(x):
                return np.unpackbits(z[x],count=nat.shape[-1],axis=-1,bitorder='little').astype(bool)
            a=unpack('pred')
            ordinary=unpack('original')
            assert (a[:,:,0]==ordinary[:,None]).all()
            sel=oldpos(c)[None,:,1]==order[:,6,None]
            for arm,k in ((0,0),(3,-1)):
                assert not ((a[:,2,k,n:]!=prev['post'][j,arm])&sel).any()
        fn=lambda x:evalflags(x,transferpos(),new)
        fo=lambda x:evalflags(x,oldpos(c),old[c],24)
        hard=nat>0
        diff=np.abs(np.diff(1/(1+np.exp(-nat.astype(float))),axis=0))[0]
        rank=dict(n=len(nat[0,0]),err=z['err'],ideal=z['ideal_mismatch'],
                  changed=np.sum(hard[0]!=hard[1],axis=-1),prob=diff.sum(-1),
                  new=fn(hard[...,:n]),old=fo(hard[...,n:]),
                  new_brier=task_brier(nat[...,:n],new),old_brier=task_brier(nat[...,n:],old[c]))
        np.savez_compressed(PUB/f'rank{c}.npz',**rank)
        rnew=fn(a[...,:n]).mean(-1)
        rold=fo(a[...,n:]).sum(-1)/OLD
        rev=np.stack([rold[k,...,order[k,-1]] for k in range(len(j))])
        past=(rold.sum(-1)-rev)/7
        performance=np.stack([rnew.mean(-1),rev,past],axis=-1)
        probe=z['probe'].mean(2)
        metrics=np.concatenate([performance-performance[:,:,:1],probe[:,:,:1]-probe,
                                z['impact']],axis=-1)
        out.append(dict(group=np.full(len(j),c),index=j,keep=z['keep'],metrics=metrics,
                        new=rnew,prior=rold,order=order))
    np.savez_compressed(PUB/'timing.npz',**{k:np.concatenate([o[k] for o in out]) for k in out[0]})


if __name__=='__main__':
    main()
