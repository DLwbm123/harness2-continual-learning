"""Local sealed evaluation for first service requests. No evaluation data on the training worker."""
from pathlib import Path
import sys,json
import numpy as np
from split import HERE,OUT,OLD,ROOT,read,raw,selection

sys.path.insert(0,str(ROOT/'phase210'))
import verified as previous
from verified import evalflags,truths,oldpos,orders

PUBLIC=HERE/'recorded'
TASKS=[(238,239,350,224),(240,241,351,228),(242,243,352,232)]
PREFLIGHT=236
CAPTURE=237


def job(n):
    root=OUT/str(n)
    assert (root/'exit1').read_text().strip()=='0'
    d=read(root/'complete.json')
    b=read(root/'budget.json')
    assert b['start']<d['sealed']<b['deadline'] and d['gpu']=='2' and d['train_gt'] is False
    return d


def training(x,tags):
    u=x['checks']
    counts=x['counts'][:,:,0]
    assert u.shape==(2,64,2,7,16) and np.isfinite(u).all()
    assert np.array_equal(x['order'],list(orders()))
    assert np.array_equal(counts[0],counts[1])
    assert (u[...,9]<1.e-6).all()
    assert (u[...,7]<=u[...,6]+1.e-7).all()
    assert (u[...,5]<=u[...,4]).all()
    assert (u[...,3]<=np.minimum(u[...,1],u[...,2])).all()
    assert (u[...,4]<=u[...,0]).all()
    assert np.allclose(u[:,:,0,:,7],u[:,:,1,:,6])
    d,i,l,r,s,h,a=[u[:,:,:,tags.index(k),:] for k in ('D','I','L','R','S','HD','AD')]
    assert np.array_equal(d[...,4],d[...,3]) and np.array_equal(d[...,4],r[...,4])
    assert np.array_equal(i[...,4],i[...,1]) and np.array_equal(l[...,4],l[...,2])
    assert np.allclose(d[...,7],s[...,7])
    assert (d[counts==0]==0).all()
    assert (d[counts>0][...,0]>0).all() and (a[...,0]>0).all()
    assert np.array_equal(d[:,:,0,:4],i[:,:,0,:4]) and np.array_equal(i[:,:,0,:4],l[:,:,0,:4])
    assert (d[...,3]>0).sum()>0


def preflight():
    d=job(PREFLIGHT)
    assert d['inputs'] is None and d['seed']==350
    for c in (0,1):
        with np.load(OUT/str(PREFLIGHT)/f'out{c}.npz') as f:
            assert set(f.files)=={'order','counts','checks','stored'}
            training(f,d['diagnostic'])
            assert not f['stored'].any()
            for i in (0,1):
                u=f['checks'][i,:,:,0]
                eligible=f['counts'][i,:,0]>0
                q=u[eligible]
                print('training only',c,i,int(eligible.sum()),int(q[...,4].sum()),int(q[...,5].sum()),
                      int((q[...,4]>0).sum()),float(q[...,9].max()),float(q[...,10].max()))


def input_order():
    manifest=selection()
    for k,obj in manifest.items():
        assert obj==read(OUT/'initial'/(k+'.json'))
    data=manifest['inputs']
    d=job(CAPTURE)
    assert job(PREFLIGHT)['sealed']<read(OUT/str(CAPTURE)/'budget.json')['start']
    fields=[[-5,t,i,h,j,v['spec']] for t,b in enumerate(data['cases']) for i,v in enumerate(b)
            for h in range(len(v['turns'])) for j in range(len(data['exam'][str(v['spec'])]['fields']))]
    assert len(fields)==3769
    for tag in ('primary','secondary'):
        count,bad,*_=d['inputs'][tag]
        assert count==len(fields) and bad<.001*count
        with np.load(OUT/str(CAPTURE)/(tag+'.npz')) as f:
            assert np.array_equal(f['rows'],fields)
            if tag=='primary':
                raw_base=f['margin']>0
    return manifest,np.array(fields),raw_base


def verify(n,m,seed,ref):
    d=job(n)
    old=previous.job(ref)
    v=job(m)
    assert old['seed']==d['seed']==seed and v['source']==n and d['inputs']==CAPTURE
    assert job(CAPTURE)['sealed']<read(OUT/str(n)/'budget.json')['start']
    assert d['sealed']<read(OUT/str(m)/'budget.json')['start']
    assert len(d['mismatch'])==2 and max(d['mismatch'])<.001*3769
    assert d['slots']==list(range(1,len(d['arms'])))
    names=d['arms']
    assert names[:11]=='O P F Z H T UF UZ UH UT AT'.split()
    expected=[]
    for c in (0,1):
        with np.load(OUT/str(n)/f'out{c}.npz') as f:
            x={k:f[k] for k in f.files}
        assert np.isfinite(x['checks']).all()
        training(x,d['diagnostic'])
        if seed==350:
            with np.load(OUT/str(PREFLIGHT)/f'out{c}.npz') as f:
                assert np.allclose(x['checks'],f['checks'],atol=1.e-9,rtol=1.e-6)
        with np.load(OLD/str(ref)/f'out{c}.npz') as f:
            assert np.array_equal(x['counts'],f['counts'])
            for k in ('post','before','final'):
                axis=3 if k=='before' else 2
                a=x[k].take(range(11),axis=axis)
                b=f[k].take([old['arms'].index(k) for k in names[:11]],axis=axis)
                assert np.array_equal(a,b),(n,k,c,int((a!=b).sum()))
        assert x['transfer'].shape==(2,64,len(names),2,3769)
        empty=x['counts'][:,:,0]==0
        for k in ('post','final','transfer','pretransfer','before'):
            early=k in ('pretransfer','before')
            y=x[k].swapaxes(2,3) if early else x[k]
            assert y.dtype==bool
            for a in set(names)-{'O','P','AT','AD'}:
                assert np.array_equal(y[empty][:,names.index(a)],y[empty][:,1]),(k,a)
            if early:
                for a in names[11:]:
                    refname={'HD':'T','AD':'AT'}.get(a,'UT')
                    assert np.array_equal(y[:,:,names.index(a),0],y[:,:,names.index(refname),0]),(a,refname)
                for a,b in [('D','D7'),('B','D8')]:
                    assert np.array_equal(y[:,:,names.index(a),1],y[:,:,names.index(b),1])
        assert np.all(x['stored'].sum(1)==1) and not empty[x['stored']].any()
        for t,j in np.argwhere(x['stored']).tolist():
            assert j==np.argmax(~empty[t])
            expected.extend((c,t,j,slot,stem) for slot in d['slots'] for stem in ('w','early'))
    trials=v['results']
    assert sorted(expected)==sorted((r['c'],r['condition'],r['j'],r['k'],r['stage']) for r in trials)
    assert not v['shifted'] and all(r['rank']==1 and r['online']==128 and r['full']==3769 and
           r['error']<.02*r['online'] and r['different']<.001*r['full'] for r in trials)
    print(n,seed,'verified',*[sum(q[k] for q in trials) for k in ('error','online','different','full')])


def references(data,ids):
    from collections import defaultdict
    lookup=defaultdict(list)
    refs=[[None]*len(b) for b in ids]
    for t,b in enumerate(ids):
        for i,(file,row,k,start) in enumerate(b):
            assert start==0
            lookup[file].append((row,t,i,k))
    for file,items in lookup.items():
        dialogues=raw('dev',f'dialogues_{file:03d}')
        for row,t,i,k in items:
            turns=dialogues[row]['turns']
            v=data['cases'][t][i]
            spec=data['exam'][str(k)]
            assert v['spec']==k and v['prefix']==''
            y=[]
            for j,(prev,text) in enumerate(v['turns']):
                assert prev==('' if j==0 else turns[2*j-1]['utterance'][:700])
                assert text==turns[2*j]['utterance'][:700]
                frames=[f for f in turns[2*j]['frames'] if f['service']==spec['service']]
                assert len(frames)==1
                state=frames[0]['state']['slot_values']
                y.append([bool(state.get(field)) for field,_ in spec['fields']])
            refs[t][i]=np.asarray(y,bool)
    return refs


def score():
    manifest,rows,base=input_order()
    assert [s for n,m,s,_ in TASKS]==[350,351,352]
    for spec in TASKS:
        verify(*spec)
    # All three native replays and the common old streams must pass first.
    fresh=references(manifest['inputs'],manifest['local_ids'])
    older=truths()
    PUBLIC.mkdir(exist_ok=True)
    for n,m,seed,ref in TASKS:
        d=job(n)
        for c in (0,1):
            with np.load(OUT/str(n)/f'out{c}.npz') as f:
                keep={k:f[k] for k in ('counts','order','checks')}
                keep.update(arms=np.asarray(d['arms']),base=evalflags(base,rows,fresh),
                    transfer=evalflags(f['transfer'],rows,fresh),pretransfer=evalflags(f['pretransfer'],rows,fresh))
                for k in ('post','final','before'):
                    keep[k]=evalflags(f[k],oldpos(c),older[c],24)
            np.savez_compressed(PUBLIC/f's{n}_{c}.npz',**keep)
        print('first service scored',n,seed,flush=True)


if __name__=='__main__':
    score()
