"""Local only. Validate seals, paired chronology, native forwards and common old trajectories before scoring."""
from pathlib import Path
import json,sys
from collections import defaultdict
import numpy as np
from splitter import ROOT,HERE,OUT,raw,key,read
sys.path.insert(0,str(ROOT/'phase153'))
from private import evalflags,truths,oldpos,orders

PUBLIC=HERE/'recorded'


def job(n):
    folder=OUT/str(n)
    assert (folder/'exit1').read_text().strip()=='0'
    doc=read(folder/'complete.json')
    limits=read(folder/'budget.json')
    assert limits['start']<doc['sealed']<limits['deadline'] and doc['gpu']=='2' and not doc['train_gt']
    return doc


def validate_new(x,d,c):
    names=d['arms']
    counts=x['counts'][:,:,0]
    assert (x['rotation']<1.e-5).all() and np.isfinite(x['transport']).all()
    assert x['middle'].shape[:5]==(2,64,2,2,len(d['curve']))
    with np.load(PUBLIC/'opportunities.npz') as check:
        assert np.array_equal(x['schedule'],check['schedule'][c])
        if d['seed']==350:
            assert np.array_equal(x['selection'],check['selection'][c])
            assert np.allclose(x['weak'],check['weak'][c])
    assert np.array_equal(x['schedule'][:,:,0],counts)
    if d['seed']==350:
        with np.load(OUT/'216'/f'out{c}.npz') as b:
            labels=job(216)['arms']
            for key in ('post','final','before'):
                axis=3 if key=='before' else 2
                for tag in ('T','UF','UZ','UH','UT'):
                    got=x[key].take(names.index(tag),axis=axis)
                    want=b[key].take(labels.index(tag),axis=axis)
                    assert np.array_equal(got,want),(key,c,tag,int((got!=want).sum()))
    for key in ('transfer','post','final','pretransfer','before'):
        values=x[key].swapaxes(2,3) if key in ('pretransfer','before') else x[key]
        for mask,subset in [(counts==0,['F','Z','H','T','UF','UZ','UH','UT','QT','RT','JT','XT','Hc','Pc','Tc','PTc','UTc','PUTc']),
                            (x['schedule'][:,:,2]==0,['MT']),(x['schedule'][:,:,4]==0,['NT'])]:
            slice_=values[mask]
            assert (slice_[:,[names.index(k) for k in subset]]==slice_[:,1:2]).all(),key
        for i,j in [(0,1),(0,2),(1,2)]:
            mask=x['selection'][:,:,i]==x['selection'][:,:,j]
            subset=values[mask]
            assert (subset[:,names.index('AEI'[i]+'T')]==subset[:,names.index('AEI'[j]+'T')]).all()


def inspect(n,verification,alias):
    d=job(n)
    v=job(verification)
    idata=d['inputs']
    assert job(idata)['sealed']<read(OUT/str(n)/'budget.json')['start']
    assert v['source']==n and d['sealed']<read(OUT/str(verification)/'budget.json')['start']
    data=read(OUT/alias/'inputs.json')
    locs=read(OUT/alias/'local_ids.json')
    assert len(locs)==len(data['cases'])>=10 and min(map(len,locs))>=16
    fields=[[t,i,h,j,c['spec']] for t,b in enumerate(data['cases']) for i,c in enumerate(b)
             for h in range(len(c['turns'])) for j in range(len(data['exam'][str(c['spec'])]['fields']))]
    with np.load(OUT/str(idata)/'primary.npz') as archive:
        rr,base=archive['rows'],archive['margin']>0
    assert np.array_equal(rr[:,1:],fields) and (rr[:,0]==-5).all()
    assert len(d['mismatch'])==2 and max(d['mismatch'])<.001*len(rr)
    with np.load(OUT/str(idata)/'secondary.npz') as archive:
        assert np.array_equal(rr,archive['rows'])
    for tag in ('primary','secondary'):
        size,bad,*_=job(idata)['inputs'][tag]
        assert size==len(rr) and bad<.001*size
    arms=d['arms']
    expected=[];shifted=[]
    groups=[]
    for c in (0,1):
        with np.load(OUT/str(n)/f'out{c}.npz') as f:
            x={k:f[k] for k in f.files}
        groups.append(x)
        assert all(np.isfinite(z).all() for z in x.values())
        assert np.array_equal(x['order'],list(orders()))
        assert x['transfer'].shape==(2,64,len(arms),2,len(rr))
        with np.load(OUT.parent/'phase169'/'196'/f'out{c}.npz') as old:
            prev=read(OUT.parent/'phase169'/'196'/'complete.json')['arms']
            assert np.array_equal(x['counts'],old['counts'])
            for label in ('O','P','F','Z','H','Hc','Pc'):
                if label in arms and d.get('seed',350)==350:
                    for k in ('post','final','before'):
                        axis=3 if k=='before' else 2
                        a=x[k].take(arms.index(label),axis=axis)
                        b=old[k].take(prev.index(label),axis=axis)
                        assert np.array_equal(a,b),(c,k,label,int((a!=b).sum()))
        zero=~x['counts'].any(2)
        if d.get('curve'):
            validate_new(x,d,c)
        else:
            for k in ('final','transfer','post'):
                assert (x[k][zero][:,1:]==x[k][zero][:,1:2]).all()
            for k in ('before','pretransfer'):
                assert (x[k][zero][:,:,1:]==x[k][zero][:,:,1:2]).all()
        assert np.array_equal(x['stored'].sum(1),[1,1]) and not zero[x['stored']].any()
        if 'matched' in x:
            with np.load(OUT/'211'/'assign.npz') as z:
                assert (x['matched']==z['stats'][c][None]).all()
        for cond,j in np.argwhere(x['stored']).tolist():
            for stem in ('w','early'):
                expected.extend((c,cond,j,k,stem) for k in d['slots'])
                shifted.extend((c,cond,j,k,stem) for k in range(len(d['slots'])+1,len(arms)))
    for results,target in [(v['results'],expected),(v['shifted'],shifted)]:
        assert sorted((q['c'],q['condition'],q['j'],q['k'],q['stage']) for q in results)==sorted(target)
        assert all(q['error']<q['online']*.02 and q['different']<q['full']*.001 for q in results)
        print(n,'verified',*[sum(q[k] for q in results) for k in ('error','online','different','full')])
    return d,groups,rr,base


def references(alias):
    folder=OUT/alias
    part=read(folder/'source.json')['split']
    data=read(folder/'inputs.json')
    ids=read(folder/'local_ids.json')
    wanted=defaultdict(list)
    truth=[[None]*len(g) for g in ids]
    for t,b in enumerate(ids):
        for i,(file,row,k,h) in enumerate(b):
            wanted[file].append((row,t,i,k,h))
    for file,items in wanted.items():
        source=raw(part,f'dialogues_{file:03d}')
        for row,t,i,k,h in items:
            spec=data['exam'][str(k)]
            v=data['cases'][t][i]
            turns=source[row]['turns']
            assert v['spec']==k
            prefix='\n'.join(('Assistant: ' if u%2 else 'User: ')+a['utterance']
                             for u,a in enumerate(turns[:h-1]))[-1200:]
            assert prefix==v['prefix']
            y=[]
            for j,(prev,now) in enumerate(v['turns']):
                u=h+2*j
                assert (prev,now)==(turns[u-1]['utterance'][:700],turns[u]['utterance'][:700])
                frames=[f for f in turns[u]['frames'] if f['service']==spec['service']]
                assert len(frames)==1
                values=frames[0]['state']['slot_values']
                y.append([bool(values.get(name)) for name,_ in spec['fields']])
            truth[t][i]=np.asarray(y,bool)
    return truth


def inspect_splits():
    used=set()
    ids=set()
    ops={}
    for name in ('pilot','replica','once','twice'):
        data=read(OUT/name/'inputs.json')
        locs=read(OUT/name/'local_ids.json')
        split=read(OUT/name/'source.json')['split']
        seen={key(c) for row in data['cases'] for c in row}
        chosen={(split,i,j) for grp in locs for i,j,*_ in grp}
        assert len(seen)==len(chosen)==sum(map(len,locs)) and not seen&used and not chosen&ids
        used.update(seen)
        ids.update(chosen)
        ops[name]=[(data['exam'][str(g[0][2])]['service'],data['exam'][str(g[0][2])]['intent']) for g in locs]
    assert ops['once']==ops['twice'] and ops['pilot']==ops['replica']
    new=np.array([item not in ops['pilot'] for item in ops['once']])
    assert len(new)==20 and new.sum()==16
    return new


def score_jobs(items):
    names=[x[2] for x in items]
    if 'once' in names or 'twice' in names:
        raise RuntimeError('The final split requires all three seeds. Use final_score().')
    inspect_splits()
    verified=[inspect(*k) for k in items]
    for d,groups,rr,base in verified[1:]:
        assert d['arms']==verified[0][0]['arms']
        for x,y in zip(groups,verified[0][1]):
            for k in set(x)-{'transfer','pretransfer'}:
                assert np.array_equal(x[k],y[k]),k
    PUBLIC.mkdir(exist_ok=True)
    # Only after all the specified blocks and the live reload have passed.
    older=truths()
    for (n,verify,name),(d,groups,rr,base) in zip(items,verified):
        fresh=references(name)
        for c,x in enumerate(groups):
            keep={k:x[k] for k in ['order','counts','matched','metrics','diagnostics','gate'] if k in x}
            keep.update(arms=np.asarray(d['arms']),base=evalflags(base,rr,fresh),
                        pretransfer=evalflags(x['pretransfer'],rr,fresh),
                        transfer=evalflags(x['transfer'],rr,fresh))
            for k in ['final','post','before']:
                keep[k]=evalflags(x[k],oldpos(c),older[c],24)
            np.savez_compressed(PUBLIC/f's{n}_{c}.npz',**keep)
        print('scored',n,name,'after deployment checks')


JOBS=[(224,225,'once'),(226,227,'twice'),(228,229,'once'),(230,231,'twice'),
      (232,233,'once'),(234,235,'twice')]


def validate_pair(a,b,seed):
    d,groups,_,_=inspect(*a)
    other,second,_,_=inspect(*b)
    assert d['seed']==other['seed']==seed and d['curve']==other['curve']
    assert d['arms']==other['arms'] and [a[2],b[2]]==['once','twice']
    for x,y in zip(groups,second):
        for k in set(x)-{'pretransfer','transfer'}:
            assert np.array_equal(x[k],y[k]),k


def curve_flags(x,c,old):
    from compare import SIZES
    mid=evalflags(x['middle'],oldpos(c),old,24).sum(-1)*100/SIZES
    at=x['order'][None,:,6:,None,None,None]
    return np.take_along_axis(mid,at,-1)[...,0]


def final_score():
    unseen=inspect_splits()
    assert len(JOBS)==6 and len(set(x[0] for x in JOBS))==6
    for i,seed in enumerate((350,351,352)):
        validate_pair(JOBS[2*i],JOBS[2*i+1],seed)
    PUBLIC.mkdir(exist_ok=True)
    (PUBLIC/'test_only.json').write_text(json.dumps(unseen.tolist())+'\n')
    # No reference is accessed until all seeds and both cohorts were sealed and verified.
    older=truths()
    targets={k:references(k) for k in ('once','twice')}
    for n,verify,name in JOBS:
        fresh=targets[name]
        d=job(n)
        with np.load(OUT/str(d['inputs'])/'primary.npz') as archive:
            rr,base=archive['rows'],archive['margin']>0
        for c in (0,1):
            with np.load(OUT/str(n)/f'out{c}.npz') as x:
                keep={k:x[k] for k in ['order','counts','rotation','transport','schedule','selection','weak']}
                keep.update(arms=np.asarray(d['arms']),base=evalflags(base,rr,fresh),
                            pretransfer=evalflags(x['pretransfer'],rr,fresh),
                            transfer=evalflags(x['transfer'],rr,fresh),
                            adaptation=curve_flags(x,c,older[c]))
                for k in ['final','post','before']:
                    keep[k]=evalflags(x[k],oldpos(c),older[c],24)
            np.savez_compressed(PUBLIC/f's{n}_{c}.npz',**keep)
        print('confirmed and scored',n,d['seed'],name,flush=True)
