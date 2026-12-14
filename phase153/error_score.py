"""Local, post-seal decomposition of the original-to-support tradeoff."""
import numpy as np
from private import output,job,PUB,truths,segments
from fresh import OTHER


def aggregate(a,gold):
    # Collapse trajectories, keeping per-operation anonymous counts only.
    result=[]
    i=0
    for task in gold:
        cells=np.zeros((a.shape[1],11),dtype=np.int64)
        for y in task:
            t=i+y.size
            pred=np.maximum.accumulate(a[...,i:t].reshape(*a.shape[:2],*y.shape),axis=-2)
            fp=pred&~y
            fn=~pred&y
            early=fp.any((-1,-2))
            late=fn.any((-1,-2))
            first=(fp|fn)[...,0,:].any(-1)
            hit=~early&~late
            vals=[np.ones_like(hit),hit,early&~late,late&~early,early&late,first]
            for k,v in enumerate(vals):
                cells[:,k]+=v.sum(0)
            cells[:,6]+=fp.sum((0,2,3))
            cells[:,7]+=fn.sum((0,2,3))
            cells[:,8]+=len(a)*(~y).sum()
            cells[:,9]+=len(a)*y.sum()
            cells[:,10]+=pred.sum((0,2,3))
            i=t
        assert (cells[:,1:5].sum(1)==cells[:,0]).all()
        result.append(cells)
    assert i==a.shape[-1]
    return np.stack(result)


def main():
    assert job(164)['results'] and job(163)['streams']==128
    old=truths()
    new=segments(OTHER)
    for c in (0,1):
        z=output(163,c)
        current=aggregate(z['transfer'],new)
        prior=aggregate(z['final'],old[c])
        with np.load(PUB/f'support{c}.npz') as x:
            for key,matrix in [('transfer',current),('final',prior)]:
                assert np.array_equal(x[key].sum((0,3)),matrix[:,:,1].T)
        np.savez_compressed(PUB/f'errors{c}.npz',fresh=current,old=prior)


if __name__=='__main__':
    main()
