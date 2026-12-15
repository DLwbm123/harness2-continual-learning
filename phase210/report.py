"""Recompute scores and paired diagnostics from the anonymized arrays (numpy only)."""
from pathlib import Path
from itertools import product
import json
import sys
import numpy as np

REC=Path(__file__).resolve().parent/'recorded'
SIZES=np.array([32]*5+[24]*2+[16])


def phase(n,directory=REC):
    records=[]
    for c in (0,1):
        with np.load(directory/f's{n}_{c}.npz',allow_pickle=False) as z:
            records.append({k:z[k] for k in z.files})
    assert np.array_equal(records[0]['arms'],records[1]['arms'])
    d={k:np.concatenate([part[k] for part in records],axis=int(k!='order')) for k in records[0]
       if k not in ('arms','base')}
    d['arms']=records[0]['arms'].tolist()
    d['base']=records[0]['base']
    return d


def combine(sequence):
    batches=[phase(n) for n in sequence]
    z=batches[0].copy()
    for d in batches[1:]:
        for k in set(d)-{'transfer','pretransfer','base'}:
            assert np.array_equal(z[k],d[k]),k
    for k in ['transfer','pretransfer','base']:
        z[k]=np.concatenate([b[k] for b in batches],axis=-1)
    return z


def interval(z):
    z=np.asarray(z)
    take=np.random.default_rng(123570).integers(len(z),size=(4000,len(z)))
    lo,hi=np.quantile(z[take].mean(1),[.025,.975])
    return dict(mean=z.mean(),ci=[lo,hi],up=int((z>1.e-10).sum()),down=int((z< -1.e-10).sum()),
                each=z.tolist())


def arrays(d,t):
    order=d['order']
    scores={}
    prior=d['post'][t]
    final=d['final'][t]
    old_steps=np.stack([prior,final,prior&~final,~prior&final],2).sum(-1)*100/SIZES
    relative=np.take_along_axis(old_steps,order[:,None,None,:],axis=3)
    new=np.concatenate([d['pretransfer'][t],d['transfer'][t,:,None]],axis=1).mean(-1)*100
    assert new.shape[:3]==(128,3,len(d['arms']))
    for k,name in enumerate(d['arms']):
        entry,finish,lost,restored=relative[:,k].transpose(1,0,2)
        assert np.allclose(entry-finish,lost-restored)
        last=finish.mean(1)
        earlier=slice(0,7)
        outcomes=[last,finish[:,0],(entry-finish)[:,earlier].mean(1),
                  lost[:,earlier].mean(1),restored[:,earlier].mean(1)]
        for h in range(2):
            pos=order[:,6+h]
            before=d['before'][t,:,h,k].sum(-1)*100/SIZES
            baseline=before[np.arange(128),pos]
            outcomes.extend([baseline,entry[:,6+h],entry[:,6+h]-baseline])
        scores[name]=(new[:,:,k],np.stack(outcomes,axis=-1))
    if 'R1H' in scores:
        for kind in 'FZH':
            scores['R'+kind]=tuple((a+b)*.5 for a,b in zip(scores['R1'+kind],scores['R2'+kind]))
    return scores


def summary(scores,contrast,mask=None):
    # Linear combinations apply to within-stream contrasts, never to model inputs.
    z,w=[sum(weight*scores[k][j] for k,weight in contrast) for j in range(2)]
    if mask is None:
        mask=np.ones(len(z),bool)
    def stats(sel):
        a=z[sel,-1,0]
        older=w[sel]
        g=a.mean(-1)
        r=older[:,0]
        return dict(n=int(sel.sum()),new=interval(a.mean(0)),
                    alternate=z[sel,-1,1].mean(),checkpoints=z[sel,:,0].mean((0,2)),
                    old_vector=older.mean(0),joint=int(((g>1.e-10)&(r>=-1.e-10)).sum()),
                    old_lower=int((r< -1.e-10).sum()),
                    wtl=[int((g>1.e-10).sum()),int((np.abs(g)<=1.e-10).sum()),int((g< -1.e-10).sum())])
    result=stats(mask)
    result['groups']=[stats(mask&(np.arange(128)//64==c)) for c in range(2)]
    return result


def calculate(sequence,pairs=()):
    d=combine(sequence)
    study=dict(jobs=sequence,base=d['base'].mean()*100,settings=[])
    for t in (0,1):
        scores=arrays(d,t)
        def diff(a,b,mask=None):
            return summary(scores,[(a,1),(b,-1)],mask)
        metrics=dict(absolute={a:summary(scores,[(a,1)]) for a in scores})
        tests=[(a,'P') for a in scores if a!='P']
        tests.extend([('H','O'),('F','Z'),('H','F'),('Hc','Pc')])
        tests.extend(pairs)
        eligible=d['counts'][t,:,0]>0
        metrics['pairs']={a+'-'+b:diff(a,b) for a,b in tests if a in scores and b in scores}
        metrics['eligible']={k:diff(k,'P',eligible) for k in scores if k!='P'}
        if 'matched' in d:
            masks=dict(active=eligible,paired=d['matched'][t,:,1]>0,strict=d['matched'][t,:,2]>0)
            result={}
            for name,mask in masks.items():
                r={}
                for a in ('','R','R1','R2','G','U'):
                    if a.startswith('R') and name=='active':
                        continue
                    for k,l in [('F','P'),('Z','P'),('H','P'),('F','Z')]:
                        key=a+k+'-'+('P' if l=='P' else a+l)
                        r[key]=diff(a+k,'P' if l=='P' else a+l,mask)
                    if a:
                        r['H-'+a+'H']=diff('H',a+'H',mask)
                        r['FZ-'+a+'FZ']=summary(scores,[('F',1),('Z',-1),(a+'F',-1),(a+'Z',1)],mask)
                result[name]=r
            metrics['sources']=result
        study['settings'].append(metrics)
    return study


def save(name,result):
    (REC/name).write_text(json.dumps(result,allow_nan=False,default=lambda v:v.tolist(),separators=(',',':'))+'\n')


def display(doc):
    for k,d in enumerate(doc['settings']):
        print('condition',k)
        for name,p in d['pairs'].items():
            q=p['new'];print(name,'new,interval,alt,old,source,forget',np.round(
                [q['mean'],*q['ci'],p['alternate'],*p['old_vector'][:3]],4))


if __name__=='__main__':
    doc=calculate([212])
    save('sources.json',doc)
    display(doc)
