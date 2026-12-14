"""After both label-free runs are sealed, summarize paired field changes by operation."""
import numpy as np
from private import job,output,PUB,truths,segments
from fresh import FINAL


def compare(pred,task):
    # Condition, order, position. 2 and 7 are the same-rank control and final method.
    left=pred[:,:,2]
    right=pred[:,:,7]
    start=0
    groups=[]
    for fields in task:
        counts=np.zeros((2,11),int)
        for y in fields:
            stop=start+y.size
            a,b=[x[...,start:stop].reshape(2,64,*y.shape) for x in (left,right)]
            new=[~a&b,a&~b]
            a,b=[np.maximum.accumulate(v,axis=-2) for v in (a,b)]
            new.extend([~a&b,a&~b,(a&~y)&~b,(~a&~y)&b,(~a&y)&b,(a&y)&~b])
            counts[:,:8]+=np.array([s.sum((1,2,3)) for s in new]).T
            aa,bb=[(v==y).all((-1,-2)) for v in (a,b)]
            counts[:,8]+=(~aa&bb).sum(1)
            counts[:,9]+=(aa&~bb).sum(1)
            counts[:,10]+=len(y.reshape(-1))*64
            start=stop
        groups.append(counts)
    assert start==left.shape[-1]
    return np.stack(groups,axis=1)


def main():
    assert not job(167)['train_gt'] and job(168)['results']
    truth=segments(FINAL)
    old=truths()
    items=[]
    for c in range(2):
        x=output(167,c)
        rec={'new':compare(x['transfer'][:,:,0],truth),'old':compare(x['final'],old[c])}
        with np.load(PUB/f'cross{c}.npz') as r:
            y=r['transfer'][:,:,0]
            assert np.array_equal(rec['new'][...,8],(~y[:,:,2]&y[:,:,7]).sum((1,3)))
            assert np.array_equal(rec['new'][...,9],(y[:,:,2]&~y[:,:,7]).sum((1,3)))
        items.append(rec)
    np.savez_compressed(PUB/'switches.npz',**{k:np.stack([v[k] for v in items]) for k in ('new','old')})


if __name__=='__main__':
    main()
