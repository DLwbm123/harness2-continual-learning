"""Local scorer. No user state is read until identities, seals and deployment are checked."""
import sys
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'phase153'))
from private import evalflags,segments,orders,truths,oldpos
from native_score import check_split
from fresh import FRESH,OTHER,FINAL
from compare import old_stats,interval
OUT=ROOT/'runs'/HERE.name
PUB=HERE/'recorded'


def read(p):
    return json.loads(p.read_text())


def job(n):
    d=OUT/str(n)
    assert (d/'exit1').read_text().strip()=='0'
    meta=read(d/'complete.json')
    assert meta['gpu']=='2' and meta['train_gt'] is False
    return meta


def read_group(n,c):
    with np.load(OUT/str(n)/f'out{c}.npz') as z:
        assert all(np.isfinite(z[k]).all() for k in z.files)
        return {k:z[k] for k in z.files}


def check(n,verify,alias,extra):
    cfg=job(n)
    review=job(verify)
    data=cfg['inputs']
    assert job(data)['sealed']<read(OUT/str(n)/'budget.json')['start']
    assert review['source']==n and cfg['sealed']<read(OUT/str(verify)/'budget.json')['start']
    arms=cfg['arms']
    slots=cfg.get('slots',list(range(1,9)))
    expect=[]
    groups=[]
    with np.load(OUT/str(data)/'primary.npz') as f:
        rr=f['rows']
        base=f['margin']>0
    for c in [0,1]:
        x=read_group(n,c)
        groups.append(x)
        assert np.array_equal(x['order'],list(orders()))
        assert x['transfer'].shape==(2,64,len(arms),len(cfg['mismatch']),len(rr))
        assert all(v<.001*len(rr) for v in cfg['mismatch'])
        with np.load(OUT.parent/f'phase153/167/out{c}.npz') as prev:
            if 'writes_at' in cfg:
                assert np.array_equal(x['counts'][...,0],prev['counts'][...,0]) and not x['counts'][...,1].any()
                if 'prediction' in x:
                    v=x['prediction']
                    assert np.array_equal(v[:,:,:,0,:],np.zeros_like(v[:,:,:,0,:]))
                    for b,a in enumerate((v[:,:,1:].mean(2),v[:,:,0])):
                        choice=np.where(a[...,0]>=-1.e-10,a[...,1],-np.inf).argmax(-1)
                        assert np.array_equal(choice,x['policy'][...,b])
                        which=1+choice
                        for k in ('post','final','transfer','before','pretransfer'):
                            q=x[k]
                            if k in ('before','pretransfer'):
                                q=q.swapaxes(2,3)
                            assert np.array_equal(q[:,:,7+b],q[np.arange(2)[:,None],np.arange(64)[None,:],which])
                elif 'counterfactual' in x:
                    assert np.isfinite(x['counterfactual']).all()
                    assert not x['counterfactual'][~x['counts'].any(-1)].any()
                elif 'weights6' in x:
                    w=x['weights6']
                    assert w.min()>=0 and w.max()<=1 and x['changes'][...,4].max()<=.5+1.e-9
                    assert (x['changes'][...,1]<=x['changes'][...,0]+1.e-6).all()
                else:
                    assert x['norms'][...,0].max()<1.e-5
                assert np.array_equal(x['stored'].sum(1),[1,1]) and (x['counts'][x['stored']][:,0]>0).all()
                no=~x['counts'].any(-1)
                for k in ['final','transfer']:
                    assert (x[k][no][:,1:]==x[k][no][:,1:2]).all()
                for k in ['before','pretransfer']:
                    assert (x[k][no][:,:,1:]==x[k][no][:,:,1:2]).all()
                for k in ('final','post'):
                    assert np.array_equal(x[k][:,:,0],read_group(170,c)[k][:,:,0])
                assert np.array_equal(x['final'][:,:,1],read_group(170,c)['final'][:,:,1])
            else:
                assert np.array_equal(x['counts'],prev['counts'])
            if 'old_keep' in x:
                assert np.array_equal(x['old_keep'],prev['keep'])
            for a,k in enumerate(list('OPFSG')):
                if k in arms and ('writes_at' not in cfg or k in ('O','P')):
                    actual=x['final'][:,:,arms.index(k)]
                    target=prev['final'][:,:,[0,2,3,6,7][a]]
                    if (n in (170,174,178) or 'writes_at' in cfg) and c==0 and k=='P':
                        diag=job(172)['observations']
                        assert diag[1]['to_six']==diag[2]['to_eight']==0
                        assert np.argwhere(actual!=target).tolist()==[[0,5,906]]
                    else:
                        assert np.array_equal(actual,target),(c,k,int((actual!=target).sum()))
        for cond,j in np.argwhere(x['stored']).tolist():
            for stem in (('w','early') if 'pretransfer' in x else ('w',)):
                expect.extend((c,cond,j,k,stem) for k in slots)
        if n in (196,199):
            prior=read_group(193,c)
            for k in ('post','final'):
                assert np.array_equal(x[k][:,:,:12],prior[k])
            assert np.array_equal(x['before'][:,:,:,:12],prior['before'])
            for k in ('prediction','policy','affine','beta'):
                assert np.array_equal(x[k],prior[k])
            offsets=x['offsets']
            assert (offsets[:,:,:,:6]==offsets[:,:,:1,:6]).all()
            assert (offsets[:,:,0,:5]==offsets[:,:,0,6:]).all()
            assert (offsets[:,:,:,0]==offsets[:,:,:,3]).all()
            assert (offsets[:,:,:,6]==offsets[:,:,:,9]).all()
            assert (offsets[:,:,0,5]==x['affine'][:,:,0,2]).all()
            if n==199:
                other=read_group(196,c)
                for k in ('post','final','before','offsets'):
                    assert np.array_equal(x[k],other[k])
        if n==193:
            prior=read_group(190,c)
            prior2=read_group(187,c)
            for k in ('post','final'):
                assert np.array_equal(x[k][:,:,:6],prior[k][:,:,[0,1,2,3,5,6]])
                assert np.array_equal(x[k][:,:,6],prior2[k][:,:,4])
            assert np.array_equal(x['beta'],prior2['weights6'][:,:,1])
        if n==190:
            a=read_group(181,c)
            for k in ('post','final'):
                assert np.array_equal(x[k][:,:,:3],a[k][:,:,:3])
            assert np.array_equal(x['before'][:,:,:,:3],a['before'][:,:,:,:3])
        if n==187:
            a=read_group(184,c)
            assert np.array_equal(x['weights6'][:,:,0],a['beta'][:,:,0,0])
            for k in ('post','final'):
                assert np.array_equal(x[k][:,:,:4],a[k][:,:,[0,1,2,4]])
            assert np.array_equal(x['before'][:,:,:,:4],a['before'][:,:,:,[0,1,2,4]])
            assert np.array_equal(x['weights6'][:,:,4],x['weights6'][:,:,1][...,np.random.default_rng(183444).permutation(8)])
            assert np.allclose(x['weights6'][:,:,5],x['weights6'][:,:,1].mean(-1,keepdims=True))
        if n==184:
            ref=read_group(181,c)
            assert np.array_equal(x['beta'],ref['beta'])
            for k in ('post','final'):
                assert np.array_equal(x[k][:,:,:4],ref[k][:,:,[0,1,2,4]])
            assert np.array_equal(x['before'][:,:,:,:4],ref['before'][:,:,:,[0,1,2,4]])
            assert x['changes'][...,4].max()<=.5+1.e-9
            assert (x['changes'][:,:,0,1]<=x['raw'][...,1]+1.e-6).all()
        if n==178:
            earlier=read_group(170,c)
            for k in ('final','post'):
                assert np.array_equal(x[k][:,:,:6],earlier[k][:,:,[0,1,2,3,4,7]])
            assert np.allclose(np.where(x['length']>0,x['radius'][...,None],0),x['length'],atol=1.e-9)
            no=~x['counts'].any(-1)
            for key in ['transfer','final']:
                assert (x[key][no][:,1:]==x[key][no][:,1:2]).all()
        if n==174:
            earlier=read_group(170,c)
            for k in ('final','post'):
                assert np.array_equal(x[k][:,:,:12],earlier[k])
            for k in ('weights','affine','validation','old_keep','valid'):
                assert np.array_equal(x[k],earlier[k])
            assert (x['magnitudes'][...,1]<=x['magnitudes'][...,0]+1.e-9).all()
            assert (x['stability'][...,1]>=-1.e-10).all()
            assert x['clean'].min()>=0 and x['clean'].max()<=1
        if arms[:12]==list('OPFSGJMDVBAN'):
            w=x['weights']
            assert w.min()>=0 and w.max()<=1 and not np.any(w.transpose(0,1,3,2,4)[x['counts']==0])
            d=x['validation']-x['validation'][:,:,:1]
            assert np.array_equal(x['valid'],(d[:,:,:,0]>1.e-10)&(d[:,:,:,2]<=1.e-10))
            for key in ['transfer','final']:
                q=x[key]
                for a,b,k in [(5,3,2),(8,7,4)]:
                    t=x['valid'][:,:,k]
                    assert np.array_equal(q[:,:,a][t],q[:,:,b][t])
                    assert np.array_equal(q[:,:,a][~t],q[:,:,1][~t])
                no=(x['counts']==0).all(-1)
                assert (q[no][:,1:]==q[no][:,1:2]).all()
    checks=review['results']
    assert [(z['c'],z['condition'],z['j'],z['k'],z.get('stage','w')) for z in checks]==expect
    assert all(z['error']/z['online']<.02 and z['different']/z['full']<.001 for z in checks)
    assert len(checks) and len({(z['c'],z['condition']) for z in checks})==4
    if 'offset_slots' in cfg:
        shifted=review['shifted']
        target=[(c,t,j,k,h) for c,t,j,slot,h in expect if slot==1 for k in range(11,len(arms))]
        assert sorted((z['c'],z['condition'],z['j'],z['k'],z['stage']) for z in shifted)==sorted(target)
        assert all(z['error']/z['online']<.02 and z['different']/z['full']<.001 for z in shifted)
        print('thresholds',len(shifted),'online',sum(z['error'] for z in shifted),'full',sum(z['different'] for z in shifted))
    dims=check_split(OUT/alias,(FRESH,OTHER,FINAL,*[OUT/k for k in extra]))
    print('deployment checked',len(checks),'live discrepancies',sum(z['error'] for z in checks),
          'of',sum(z['online'] for z in checks),'replay',sum(z['different'] for z in checks),
          'of',sum(z['full'] for z in checks),'data',dims)
    return cfg,groups,rr,base


def score(n,verify,alias,extra=(),more=None,verified=None):
    cfg,groups,rr,base=check(n,verify,alias,extra) if verified is None else verified
    if more is not None:
        more(cfg,groups)
    # The sampler has no dependency on state labels. The following reads are local only.
    fresh=segments(OUT/alias)
    old=truths()
    for c,x in enumerate(groups):
        candidate={k:v for k,v in x.items() if k not in ('post','final','transfer','before','pretransfer')}
        if 'pretransfer' in x:
            candidate.update(pretransfer=evalflags(x['pretransfer'],rr,fresh),
                             before=evalflags(x['before'],oldpos(c),old[c],24))
        candidate.update(arms=np.array(cfg['arms']),base=evalflags(base,rr,fresh),
                         transfer=evalflags(x['transfer'],rr,fresh),
                         post=evalflags(x['post'],oldpos(c),old[c],24),
                         final=evalflags(x['final'],oldpos(c),old[c],24))
        np.savez_compressed(PUB/f's{n}_{c}.npz',**candidate)
    print('sealed and scored',n)


def both():
    older=('pilot','replica','lift','stream','bounded','reference','content','forecast')
    pref=check(196,197,'first',older)
    last=check(199,200,'second',(*older,'first'))
    ids=[]
    for alias in ('first','second'):
        ids.append([b[0][2] for b in read(OUT/alias/'local_ids.json')])
    groups={k:i for i,k in enumerate(sorted(set(sum(ids,[]))))}
    assert len(groups)==11 and len(set(ids[0])&set(ids[1]))==9
    codes=[[groups[k] for k in g] for g in ids]
    (PUB/'clusters.json').write_text(json.dumps(codes)+'\n')
    score(196,197,'first',verified=pref)
    score(199,200,'second',verified=last)


if __name__=='__main__':
    score(170,171,'pilot')
    score(174,175,'replica',('pilot',))
    score(178,179,'lift',('pilot','replica'))
    score(181,182,'stream',('pilot','replica','lift'))
    score(184,185,'bounded',('pilot','replica','lift','stream'))
    score(187,188,'reference',('pilot','replica','lift','stream','bounded'))
    score(190,191,'content',('pilot','replica','lift','stream','bounded','reference'))
    score(193,194,'forecast',('pilot','replica','lift','stream','bounded','reference','content'))
    both()
