"""Reproduce prior branches before evaluating any new branches."""
import numpy as np
from private import (job,output,PRIOR,PUB,oldpos,transferpos,truths,segments,
                     evalflags,orders)


def audit(c):
    x=output(156,c)
    assert np.array_equal(x['order'],list(orders()))
    with np.load(PRIOR/'151'/f'out{c}.npz') as prev:
        assert np.array_equal(x['orig_take'][:,:,3],prev['keep'])
        for k in ('post','final','transfer'):
            assert np.array_equal(x['orig_'+k][:,:4],prev[k])
        for prefix in ('orig_','small_'):
            assert np.array_equal(x[prefix+'counts'],prev['counts'])
            take=x[prefix+'take']
            proposal=x[prefix+'proposed']
            b,h=x[prefix+'gate'].transpose(3,0,1,2)
            yes=((h.min(-1)>=-1.e-10)&(h.max(-1)>1.e-10))|(
                (np.abs(h).max(-1)<=1.e-10)&(b.min(-1)>=-1.e-10)&(b.max(-1)>1.e-8))
            assert np.array_equal(take[:,:,-1],np.where(yes[...,None],proposal,-1))
            for tag in ('post','final','transfer'):
                y=x[prefix+tag]
                same=(take[:,:,-1]<0).all((1,2))
                assert (y[same,-1]==y[same,0]).all()
                none=(prev['counts']==0).all(1)
                assert (y[none]==y[none,:1]).all()
    assert (np.equal(x['orig_take'][:,:,3:4]>=0,x['orig_take'][:,:,4:10]>=0)).all()
    assert np.allclose(x['orig_dose'][:,:,3:4],x['orig_dose'][:,:,5:10])
    assert np.max(x['orig_take'][:,:,4:6])==0
    return x


def main():
    meta=job(156)
    assert meta['train_gt']==False
    both=[audit(c) for c in range(2)]
    old=truths()
    new=segments(PRIOR)
    for c,x in enumerate(both):
        data=dict(order=x['order'],arms=np.array(meta['arms']),counts=x['orig_counts'])
        for k in ('take','dose','delta','proposed','gate','transfer','post','final'):
            a,b=x['orig_'+k],x['small_'+k]
            if k in ('gate','proposed'):
                val=np.stack([a,b],axis=2)
            else:
                val=np.concatenate([a,b],axis=1 if k in ('transfer','post','final') else 2)
            if k=='transfer':
                val=evalflags(val,transferpos(),new)
            if k in ('post','final'):
                val=evalflags(val,oldpos(c),old[c],24)
            data[k]=val
        np.savez_compressed(PUB/f'match{c}.npz',**data)
        print(c,meta['arms'],np.round(data['transfer'].mean((0,2,3))*100,3))


if __name__=='__main__':
    main()
