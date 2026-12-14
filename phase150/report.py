"""Recompute paired statistics using anonymized dialogue-level outcomes only."""
import json
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PUB=HERE/'recorded'
sys.path.insert(0,str(HERE.parent/'phase125'))
from schedule import orders
SIZES={'transfer':(16,)*27,'second':(22,)*10,'first':(4,28,12,26,14,14,35,5,38,1),
       'old':(32,32,32,32,32,24,24,16)}
DIFFS=((3,0),(3,2),(3,1),(2,0),(1,0))


def validate(x,c):
    assert np.array_equal(x['order'],list(orders()))
    assert x['counts'].sum()==(97,93)[c]
    arrival=np.argsort(x['order'],axis=1)
    for k,cap in SIZES.items():
        width=max(cap)
        for name in (('post','final') if k=='old' else (k,)):
            a=x[name]
            assert a.shape==(64,4 if k=='old' else 5,len(cap),width) and a.dtype==bool
            valid=np.arange(width)<np.asarray(cap)[:,None]
            assert not a[...,~valid].any()
            off=(x['counts']==0).all(1)
            assert (a[off,:4]==a[off,0:1]).all()
            inactive=(x['keep']==-1).all((1,2))
            assert (a[inactive,0]==a[inactive,3]).all()
            if k!='old':
                assert (a[:,4]==a[:1,4]).all()
    assert not ((x['post']!=x['final'])&(arrival[:,None,:,None]==7)).any()
    for i,t in [(1,4),(2,6),(3,6)]:
        assert not ((x['post'][:,i]!=x['post'][:,0])&(arrival[:,:,None]<t)).any()
    assert (x['order'][:,-1,None]==np.arange(8)).sum(0).tolist()==[8]*8
    assert np.array_equal((x['keep']>=0),x['diag'][...,4].astype(bool).any(-1))
    assert np.isfinite(x['diag']).all()


def metrics(x):
    def rate(s,data,mask=None):
        # Aggregate repetitions within operation before resampling operations.
        m=np.ones((64,len(SIZES[s])),bool) if mask is None else mask
        v=100*data.sum(-1)/np.asarray(SIZES[s])
        return (v*m[:,None]).sum(0)/m.sum(0)
    out={k:rate(k,x[k]) for k in ('transfer','second','first')}
    prior=x['order'][:,-1,None]!=np.arange(8)
    post=x['post']; final=x['final']
    out['endpoint']=rate('old',final)
    out['post7']=rate('old',post,prior)
    out['final7']=rate('old',final,prior)
    out['lost7']=rate('old',post&~final,prior)
    out['gain7']=rate('old',~post&final,prior)
    out['forget7']=out['post7']-out['final7']
    # Exploratory check restricted to the four operations with identical
    # initial learning across all branches, averaged within operation first.
    out['early4']=rate('old',final,x['order'].argsort(axis=1)<4)
    np.testing.assert_allclose(out['forget7'],out['lost7']-out['gain7'],atol=1.e-10)
    out['zero_old']=100*x['old0'].sum(-1)[None,:]/np.asarray(SIZES['old'])
    return out


def summarize(table):
    result={}
    for name,z in table.items():
        m=z.shape[-1]
        draws=np.random.default_rng(123570).integers(m,size=(4000,m))
        item={'means':z.mean(1).tolist(),'by_op':z.tolist(),'comparisons':{}}
        for a,b in DIFFS if len(z)>3 else ():
            d=z[a]-z[b]
            se=d[draws].mean(1)
            item['comparisons']['ABCD'[a]+'-'+'ABCD'[b]]=dict(
                mean=float(d.mean()),ci=np.quantile(se,[.025,.975]).tolist(),
                better=int((d>1.e-10).sum()),worse=int((d< -1.e-10).sum()))
        result[name]=item
    return result


def mechanism(z):
    sigma,energy,r,p,ok=z['diag'].transpose(4,0,1,2,3)
    valid=sigma>1.e-10
    live=valid&(energy>0)
    d=z['keep']
    windows=z['counts']>0
    norm=z['norms'][windows]
    return dict(teaching=int(z['counts'].sum()),windows=int(windows.sum()),
                opportunities=int(windows.sum()*8),nonzero=int(valid.sum()),reachable=int(live.sum()),
                positive_r=int((live&(r>=0)).sum()),positive_p=int((live&(p>1.e-8)).sum()),
                qualified=int(ok.sum()),promoted=int((d>=0).sum()),second=int((d==1).sum()),
                activation_ties_used=int((ok.all(-1)&((r+p)[...,0]==(r+p)[...,1])).sum()),
                changed_streams=int((d>=0).any((1,2)).sum()),
                tail_fraction=float((norm[:,1]**2).sum()/(norm[:,0]**2).sum()),
                max_projection_error=float(norm[:,2].max()))


def main():
    groups=[]
    diag=[]
    for c in (0,1):
        with np.load(PUB/f'group{c}.npz',allow_pickle=False) as z:
            x={k:z[k] for k in z.files}
        validate(x,c)
        groups.append(metrics(x))
        diag.append(mechanism(x))
    # The two cohorts use the same transfer items. Average paired effects for each
    # operation before drawing. Old tasks in slot 8 differ across cohorts. Do not
    # assign inferential intervals to the across-cohort old-task averages.
    for k in ('transfer','second','first'):
        assert np.array_equal(groups[0][k][4],groups[1][k][4])
    mean={k:(groups[0][k]+groups[1][k])/2 for k in groups[0]}
    results=dict(cohorts=list(map(summarize,groups)),combined=summarize(
        {k:v for k,v in mean.items() if k in ('transfer','second','first')}),
        means={k:v.mean(1).tolist() for k,v in mean.items()},screen=diag)
    (PUB/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    for key,v in results['means'].items():
        print(key,np.round(v,5))
    for r in results['cohorts']+[results['combined']]:
        for k in ('transfer','first','second','endpoint','forget7'):
            if k not in r:
                continue
            print(k,' | '.join(f"{label} {d['mean']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
                                for label,d in r[k]['comparisons'].items() if label.startswith('D-')))
    print(diag)


if __name__=='__main__':
    main()
