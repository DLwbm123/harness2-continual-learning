"""Scoring on the answer-holding machine after sealing every candidate."""
from pathlib import Path
import json, gzip
import numpy as np
from prepare import tasks,targets

def load(r,job):
    path=r/str(job)
    assert (path/'exit1').read_text().strip()=='0'
    seal=json.loads((path/'complete.json').read_text())
    src=r/str(seal['cfg']['fitted'])
    assert (src/'exit1').read_text().strip()=='0'
    meta=json.loads((src/'complete.json').read_text())
    assert all(v['argmax']==0 for v in meta['validation'].values())
    assert meta['cfg']['seeds']==seal['cfg']['seeds']
    seeds=seal['cfg']['seeds']
    arms=meta['cfg']['arms']
    expected={(seed,t,k)for seed in seeds for t in range(11) for k in arms}
    data={}
    with gzip.open(path/'blind.jsonl.gz','rt')as f:
        for line in f:
            s,t,k,a=json.loads(line)
            assert (s,t,k) not in data and len(a)==10
            data[s,t,k]=a
    assert set(data)==expected and len(expected)==seal['count']
    o=data[seeds[0],0,arms[0]]
    for s in seeds:
        for k in arms:
            assert data[s,0,k]==o and data[s,1,k]==data[s,1,arms[0]]
        for t in range(11):
            data[s,t,'O']=o
    return data,seeds,['O']+arms

def labels(r):
    train=json.loads((r/'train.json').read_text())
    test=json.loads((r/'test.json').read_text())
    gold=[];distinct=[]
    for i,task in enumerate(tasks):
        f=r/'upstream'/'data'/task/(task+'_test.jsonl')
        rows=[json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        y=[sum(v*2**b for b,v in enumerate(targets(i,z['gold']))) for z in rows]
        assert len(y)==len(test[i]['texts']) and 'y' not in test[i]
        gold.append(np.asarray(y))
        known={' '.join(x.lower().split())for x in train[i]['texts']}
        distinct.append(np.asarray([' '.join(x.lower().split())not in known for x in test[i]['texts']]))
    return gold,distinct

def metrics(m):
    d=m[np.arange(1,11),np.arange(10)]
    forget=d[:9]-m[-1,:9]
    peaks=np.asarray([m[i+1:,i].max()-m[-1,i]for i in range(9)])
    return dict(ap=m[-1].mean(),immediate=d[:9].mean(),old=m[-1,:9].mean(),last=m[-1,9],
          forgetting=forget.mean(),bwt=-forget.mean(),fwt=(m[np.arange(1,10),np.arange(1,10)]-m[0,1:]).mean(),
          peak_loss=peaks.mean(),ap_without_pubhealth=np.delete(m[-1],8).mean(),
          old_without_pubhealth=m[-1,:8].mean(),forget_without_pubhealth=forget[:8].mean())
def ci(v):
    g=np.random.default_rng(2471501)
    v=np.asarray(v)
    boot=v[g.integers(0,len(v),(10000,len(v)))].mean(1)
    return [float(x)for x in np.percentile(boot,[2.5,97.5])]
def evaluate(r,job,write_to=None):
    # Validate completeness and agreement before opening labels.
    data,seeds,arms=load(r,job)
    gold,distinct=labels(r)
    out=dict(tasks=tasks,sizes=[len(x)for x in gold],distinct=[int(z.sum())for z in distinct],
             seeds=seeds,records={},comparisons={})
    pred={k:[np.asarray([[data[s,t,k][i] for t in range(11)]for s in seeds])for i in range(10)]for k in arms}
    results={}
    for k,by_task in pred.items():
        correct=[a==y[None,None,:]for a,y in zip(by_task,gold,strict=True)]
        assert all(c.shape==(len(seeds),11,len(g))for c,g in zip(correct,gold))
        matrix=np.stack([x.mean(2)*100 for x in correct],axis=2)
        mean=matrix.mean(0)
        q=metrics(mean)
        q['ap_distinct']=100*np.mean([x[:,-1,idx].mean()for x,idx in zip(correct,distinct)])
        results[k]=mean
        out['records'][k]=dict(metrics=q,per_seed=[metrics(m) for m in matrix],matrices=matrix.tolist(),
            old_changed=[dict(lost=int((x[:,i+1]&~x[:,-1]).sum()),regained=int((~x[:,i+1]&x[:,-1]).sum()))
                         for i,x in enumerate(correct[:9])])
        print(k,' '.join(f'{z}={q[z]:.2f}' for z in ('ap','immediate','old','last','forgetting','fwt','peak_loss','ap_distinct','ap_without_pubhealth')))
    for k,ref in [('J',v) for v in arms if v!='J']+[(v,'P')for v in arms if v not in ('J','P')]:
        d=results[k]-results[ref]
        changes=[]
        for i,y in enumerate(gold):
            a=pred[ref][i][:,-1]==y
            b=pred[k][i][:,-1]==y
            changes.append([dict(lost=int((x&~z).sum()),gained=int((z&~x).sum()))for x,z in zip(a,b)])
        q=dict(delta=d[-1].mean(),task_ci=ci(d[-1]),old=d[-1,:9].mean(),old_ci=ci(d[-1,:9]),last=d[-1,9],
            wins_ties_losses=[int((d[-1]>1e-8).sum()),int((np.abs(d[-1])<=1e-8).sum()),int((d[-1]<-1e-8).sum())],
            by_task=d[-1].tolist(),changes=changes,
            by_seed=[a['ap']-b['ap'] for a,b in zip(out['records'][k]['per_seed'],out['records'][ref]['per_seed'])])
        out['comparisons'][k+'-'+ref]=q
        if k=='J':print(k,ref,round(q['delta'],3),np.round(q['task_ci'],2),np.round(q['by_seed'],2),q['wins_ties_losses'])
    if write_to:
        write_to.parent.mkdir(exist_ok=True,parents=True)
        write_to.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    return out
if __name__=='__main__':
    import sys
    evaluate(Path('runs/phase247'),int(sys.argv[1]),Path(__file__).parent/'recorded/results.json')
