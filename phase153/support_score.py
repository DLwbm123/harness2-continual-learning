"""Independent local labels for the time-support experiment, after functional checks."""
import numpy as np
from private import (job,output,PUB,OUT,read,oldpos,truths,evalflags,segments,orders,diagnostics)
from native_score import decisions,check_split
from fresh import FRESH,OTHER


def inspect(c,arms,records,base):
    x=output(163,c)
    with np.load(PUB/f'match{c}.npz') as prev:
        assert np.array_equal(x['counts'],prev['counts'])
    assert np.array_equal(x['order'],list(orders()))
    assert x['error'].max()<1.e-8
    assert x['transfer'].shape==(64,len(arms),len(base))
    assert (x['beta']>=0).all() and (x['beta']<=1).all()
    assert (x['scalar']>=0).all() and (x['scalar']<=1).all()
    assert not x['beta'][x['counts']==0].any() and not x['lengths'][x['counts']==0].any()
    assert np.array_equal(x['keep'],decisions(x['gain']))
    accepted=np.flatnonzero(x['keep'][:,2]&(x['beta'].max((1,2))>0))
    tested=sorted({0,*accepted[:1].tolist()})
    assert [(r['j'],r['k']) for r in records if r['c']==c]==[(j,k) for j in tested for k in range(9)]
    old=oldpos(c)
    orig=output(156,c)
    assert (x['support'].sum(1)>0).all()
    for k in ('post','final'):
        assert np.array_equal(x[k][:,0],orig['small_'+k][:,0])
    for k in ('transfer','final'):
        v=x[k]
        assert v.dtype==bool
        for arm,field,yes in [(5,0,4),(6,1,None),(8,2,7)]:
            ok=x['keep'][:,field]
            assert np.array_equal(v[~ok,arm],v[~ok,3])
            if yes is not None:
                assert np.array_equal(v[ok,arm],v[ok,yes])
        no=~x['counts'].any(-1)
        assert (v[no,1]==v[no,2]).all() and (v[no,3:]==v[no,3:4]).all()
    for j,order in enumerate(x['order']):
        first=old[:,1]==order[0]
        tail=old[:,1]==order[-1]
        assert np.array_equal(x['post'][j,1,first],x['steps'][1,3,first]>0)
        assert np.array_equal(x['post'][j][:,tail],x['final'][j][:,tail])
        for k,expected in enumerate((1,2,1,1,1,1),start=3):
            assert np.array_equal(x['post'][j,k,~tail],x['post'][j,expected,~tail])
    return x


def main():
    meta=job(163)
    assert not meta['train_gt'] and not job(162)['train_gt']
    for n in (163,164):
        assert job(n-1)['sealed']<read(OUT/str(n)/'budget.json')['start']
    results=job(164)['results']
    assert all(r['different']/r['full']<.001 and r['error']/r['online']<.02 for r in results)
    assert all(r['rank']==(4 if r['k']<3 else 1) for r in results)
    with np.load(OUT/'162'/'base.npz') as z:
        rr,base=z['rows'],z['margin']>0
    data=[inspect(c,meta['arms'],results,base) for c in (0,1)]
    assert check_split(OTHER,(FRESH,))==(21,672)
    new=segments(OTHER)
    old=truths()
    for c,x in enumerate(data):
        y=oldpos(c)
        vals=np.stack([diagnostics(x['steps'][...,y[:,1]==t],task) for t,task in enumerate(old[c])])
        out={k:x[k] for k in ('order','support','counts','beta','scalar','lengths','keep','gain','error','info')}
        out.update(arms=np.array(meta['arms']),base=evalflags(base,rr,new),steps=vals,
                   transfer=evalflags(x['transfer'],rr,new),post=evalflags(x['post'],y,old[c],24),
                   final=evalflags(x['final'],y,old[c],24))
        np.savez_compressed(PUB/f'support{c}.npz',**out)
    print('validated 672 new dialogues and 448 old dialogues, all gates replayed')


if __name__=='__main__':
    main()
