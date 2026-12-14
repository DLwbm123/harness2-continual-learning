"""Verify the blind path and identities before locally opening the new outcomes."""
from collections import defaultdict
import numpy as np
from private import (job,output,PUB,OUT,PRIOR,RUN,read,oldpos,truths,evalflags,segments,orders)
from fresh import FRESH,earlier,key,docs,prefix


def check_split(folder,additional=()):
    ids=read(folder/'local_ids.json')
    data=read(folder/'inputs.json')
    history=[(RUN/'phase131','train_ids')]+[(RUN/f'phase{n}','local_ids') for n in (131,134,137,140,143)]
    history.extend((f,'local_ids') for f,_ in earlier())
    history.extend((f,'local_ids') for f in additional)
    sources=[(i,j) for f,k in history+[(folder,'local_ids')] for b in read(f/(k+'.json')) for i,j,*_ in b]
    assert len(sources)==len(set(sources))
    used={key(v) for f,k in earlier() for b in read(f/'inputs.json')[k] for v in b}
    used.update(key(v) for f in additional for b in read(f/'inputs.json')['cases'] for v in b)
    groups=read(RUN/'phase131'/'inputs.json')['groups']
    used.update(key(v) for g in groups for b in g for v in b)
    learned={b[0]['spec'] for g in groups for b in g}
    assert learned.isdisjoint(map(int,data['exam']))
    assert len(ids)==len(data['cases'])==len(data['exam'])
    items=defaultdict(list)
    for k,b in enumerate(ids):
        assert len(b)==len(data['cases'][k])
        for d,(i,j,s,h) in enumerate(b):
            v=data['cases'][k][d]
            assert v['spec']==s and key(v) not in used
            used.add(key(v))
            items[i].append((j,h,v))
    for i,cases in items.items():
        rows=docs(f'dialogues_{i:03d}')
        for j,h,v in cases:
            assert v['prefix']==prefix(rows[j]['turns'],h)
    return len(ids),sum(map(len,ids))


def decisions(x):
    b,h=x[...,0],x[...,1]
    return (((h.min(-1)>=-1.e-10)&(h.max(-1)>1.e-10))|
            ((np.abs(h).max(-1)<=1.e-10)&(b.min(-1)>=-1.e-10)&(b.max(-1)>1.e-8)))


def validate(c,ref):
    x=output(158,c)
    y=output(159,c)
    z=output(160,c)
    assert np.array_equal(x['order'],z['order']) and np.array_equal(y['order'],list(orders()))
    assert np.array_equal(x['order'],y['order'][:16:2])
    assert np.array_equal(x['mapping'],z['mapping'])
    assert np.array_equal(decisions(x['gain']),x['pick'])
    assert np.array_equal(decisions(x['linear']),x['diag'][...,3])
    assert np.array_equal(x['counts']>0,x['diag'][...,0]>0)
    assert not (x['pick']&(x['counts']==0)).any()
    assert np.sum(z['base']!=ref)==job(160)['base_flips']
    with np.load(PUB/f'match{c}.npz') as prev:
        assert (x['counts']==prev['counts'][None,:16:2]).all()
        assert list(prev['arms'])==job(159)['arms']
        off=prev['counts'].sum(-1)==0
        for a,b in ((0,11),(11,15)):
            assert (y['transfer'][off,a:b]==y['transfer'][off,a:a+1]).all()
        for k in [2,3,4,5,6,7,8,9,10,13,14]:
            same=(prev['take'][:,:,k]<0).all((1,2))
            assert np.array_equal(y['transfer'][same,k],y['transfer'][same,0 if k<=10 else 11])
    assert z['transfer'].shape==(2,8,3,len(ref)) and y['transfer'].shape==(64,15,len(ref))
    assert z['post'].shape==z['final'].shape==(2,8,3,len(oldpos(c)))
    for i in range(2):
        for j,order in enumerate(x['order']):
            mp=x['mapping'][i,j]
            count=x['counts'][i,j]
            picks=x['pick'][i,j]
            assert (mp[:4]==mp[:4,:1]).all() and (mp[:6,0]==mp[:6,2]).all()
            assert (mp[-1,0]!=mp[-1,2])==bool(picks.any())
            assert (mp[-1,1]==mp[-1,2])==bool(((count>0)==picks).all())
            assert (mp[-1,1]!=mp[-1,0])==bool(count.any())
            for a,b in [(0,1),(0,2),(1,2)]:
                if mp[-1,a]==mp[-1,b]:
                    for k in ('transfer','final','diag'):
                        assert np.array_equal(z[k][i,j,a],z[k][i,j,b])
                mask=np.isin(oldpos(c)[:,1],order[mp[:,a]==mp[:,b]])
                assert np.array_equal(z['post'][i,j,a,mask],z['post'][i,j,b,mask])
            mask=oldpos(c)[:,1]==order[-1]
            assert np.array_equal(z['post'][i,j,:,mask],z['final'][i,j,:,mask])
    return x,y,z


def main():
    assert not job(157)['train_gt'] and not job(158)['train_gt'] and not job(159)['train_gt']
    assert job(160)['native'] and job(160)['layers']==job(158)['layers']==[23,47]
    for n in (158,159,160):
        assert job(n-1)['sealed']<read(OUT/str(n)/'budget.json')['start']
    with np.load(OUT/'159'/'base.npz') as z:
        rr,base=z['rows'],z['pred']
    assert len(rr)==len(base)==3489 and (rr[:,0]==-5).all()
    both=[validate(c,base) for c in range(2)]
    assert np.array_equal(both[0][2]['base'],both[1][2]['base'])
    count=len(rr)+sum(len(oldpos(c))+int(both[c][2]['positions'].sum()) for c in (0,1))
    assert count==job(160)['positions']
    assert check_split(FRESH)==(23,552)
    # At this point all paths, neutral inputs and duplicated endpoints have passed validation.
    new=segments(FRESH)
    old=truths()
    for c,(x,y,z) in enumerate(both):
        newflags=lambda raw:evalflags(raw,rr,new)
        priorflags=lambda raw:evalflags(raw,oldpos(c),old[c],24)
        np.savez_compressed(PUB/f'confirmation{c}.npz',order=y['order'],transfer=newflags(y['transfer']),
                            base=newflags(base))
        out={k:x[k] for k in ('order','mapping','pick','gain','counts','linear','diag','losses')}
        out.update(transfer=newflags(z['transfer']),base=newflags(z['base']),post=priorflags(z['post']),
                   final=priorflags(z['final']),old0=priorflags(z['old0']),changes=z['diag'],positions=z['positions'])
        np.savez_compressed(PUB/f'live{c}.npz',**out)
    print('sealed',count,'positions. No source dialogue overlap.')


if __name__=='__main__':
    main()
