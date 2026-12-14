"""Reproduce matched comparisons and paired uncertainty from public outcome arrays."""
import json
from pathlib import Path
import numpy as np
PUB=Path(__file__).resolve().parent/'recorded'
SIZES=np.array([32]*5+[24,24,16])
PAIRS=['D-M','D-U','D-T','D-A','D-C','J-D','J-A','a-A','b-a','d-a','j-a','j-d']


def interval(d):
    n=len(d)
    sample=np.random.default_rng(123570).integers(n,size=(4000,n))
    return dict(mean=float(d.mean()),ci=np.quantile(d[sample].mean(1),[.025,.975]).tolist(),
                up=int((d>1.e-10).sum()),down=int((d< -1.e-10).sum()))


def old_stats(post,final,order):
    arrival=order.argsort(axis=1)
    assert post.shape==final.shape==(len(order),post.shape[1],8,32)
    assert not ((post!=final)&(arrival[:,None,:,None]==7)).any()
    assert not (post|final)[...,np.arange(32)>=SIZES[:,None]].any()
    def rate(x,mask):
        v=x.sum(-1)*100/SIZES
        assert (mask.sum(0)>0).all()
        return (v*mask[:,None]).sum(0)/mask.sum(0)
    out={'endpoint':rate(final,arrival<8)}
    for key,mask in [('first',arrival==0),('middle',(arrival>0)&(arrival<7)),('all7',arrival<7)]:
        for tag,data in [('post',post),('final',final),('lost',post&~final),('recovered',~post&final)]:
            out[key+'_'+tag]=rate(data,mask)
        x=out[key+'_post']-out[key+'_final']
        assert np.allclose(x,out[key+'_lost']-out[key+'_recovered'])
        out[key+'_forget']=x
    return out


def include_mean(arms,x):
    u=[arms.index('U'+str(t)) for t in range(4)]
    return np.concatenate([x,x[u].mean(0,keepdims=True)])


def arm_stats(x):
    n=x['counts'].astype(bool).sum()
    k=x['take']
    assert np.equal(k[:,:,3:4]>=0,k[:,:,4:10]>=0).all()
    assert np.allclose(x['dose'][:,:,3:4],x['dose'][:,:,5:10])
    counts=(k>=0).sum((0,1,3))
    offer=(x['proposed']>=0).any(-1).sum((0,1))
    wins=(k>=0).any(-1).sum((0,1))
    metrics=np.stack([counts,wins,((x['dose']**2).sum((0,1))/n)**.5,
                      (x['delta'][...,0].sum((0,1))/n)**.5,
                      (x['delta'][...,1].sum((0,1))/n)**.5,
                      100*x['delta'][...,2].sum((0,1))/n],axis=1)
    return dict(active=int(n),proposed=offer.tolist(),effects=metrics.tolist())


def summarize(arms,tables,pairs=PAIRS):
    out={'arms':arms}
    for k in tables[0]:
        z=np.stack([r[k] for r in tables])
        res={'means':z.mean(2).tolist(),'average':z.mean((0,2)).tolist(),'diff':{}}
        for code in pairs:
            i,j=[arms.index(t) for t in code.split('-')]
            delta=z[:,i]-z[:,j]
            stats=[interval(d) for d in delta]
            if k in ('transfer','fresh'):
                stats.append(interval(delta.mean(0)))
            res['diff'][code]=stats
        out[k]=res
    return out


def run(fresh=False):
    tables=[]
    mech=[]
    for c in range(2):
        with np.load(PUB/f'match{c}.npz',allow_pickle=False) as z:
            names=z['arms'].tolist()
            r=old_stats(z['post'],z['final'],z['order'])
            r['transfer']=100*z['transfer'].mean((0,3))
            mech.append(arm_stats(z))
            if fresh:
                with np.load(PUB/f'confirmation{c}.npz',allow_pickle=False) as y:
                    assert np.array_equal(y['order'],z['order'])
                    r['fresh']=100*y['transfer'].mean((0,3))
            tables.append({k:include_mean(names,v) for k,v in r.items()})
    out=summarize(names+['U'],tables)
    out['mechanism']=mech
    print(out['arms'])
    for k in ['transfer','endpoint','first_forget','middle_forget','all7_forget']+(['fresh'] if fresh else []):
        print(k,np.round(out[k]['average'],3))
    for k in (['fresh'] if fresh else ['transfer']):
        for key,items in out[k]['diff'].items():
            print(key,np.round([[r['mean']]+r['ci'] for r in items],3).tolist())
    (PUB/('confirmation.json' if fresh else 'matched.json')).write_text(json.dumps(out,indent=1)+'\n')
    return out


if __name__=='__main__':
    run()
