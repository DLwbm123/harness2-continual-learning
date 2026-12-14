"""Audit the sealed no-label branch before exporting adaptation annotations."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parent/'runs'
OUT=RUN/'phase153'
PRIOR=RUN/'phase150'
PUB=HERE/'recorded'


def read(path):
    return json.loads(path.read_text())


def job(n):
    d=OUT/str(n)
    assert (d/'exit1').read_text().strip()=='0'
    info=read(d/'complete.json')
    assert info['gpu']=='2'
    return info


def output(n,c):
    with np.load(OUT/str(n)/f'out{c}.npz',allow_pickle=False) as z:
        assert all(np.isfinite(z[k]).all() for k in z.files)
        return {k:z[k] for k in z.files}


def positions():
    with np.load(PRIOR/'150'/'index.npz',allow_pickle=False) as z:
        return z['rows']


def verify():
    assert not job(153)['train_gt']
    rows=positions()
    for c in (0,1):
        z=output(153,c)
        m=z['margin']
        pos=rows[(rows[:,0]==c)&(rows[:,2]>=24)]
        assert m.shape==(2,4,len(pos)) and z['trace'].shape==(8,2,4,4)
        with np.load(PRIOR/'151'/f'out{c}.npz',allow_pickle=False) as prev:
            assert np.array_equal(m[0,0]>0,prev['old0'])
            for t in range(8):
                src=prev['order'][:,0]==t
                subset=pos[:,1]==t
                assert src.sum()==8
                assert np.all(prev['post'][src][:,:,subset]==(m[0,3,subset]>0)),(c,t)
        print('exact first-task replay',c,len(pos))


if __name__=='__main__':
    verify()
    assert not (OUT/'154'/'complete.json').exists()
    with np.load(RUN/'phase131'/'events.npz',allow_pickle=False) as z:
        mask=z['rows'][:,2]<8
        rows,events=z['rows'][mask],z['events'][mask]
    assert len(np.unique(rows[:,:3],axis=0))==128
    assert np.array_equal(rows,positions()[(positions()[:,0]>=0)&(positions()[:,2]<8)])
    np.savez_compressed(OUT/'train.npz',rows=rows,events=events)
    print('adaptation-only positions',len(rows))
