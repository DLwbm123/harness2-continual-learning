"""Two blinded cohorts. Aggregate dialogues within a shared operation before resampling it."""
from pathlib import Path
import numpy as np
import json
from report import write_json,PUB,interval,old_stats
from compare import SIZES
from quality import concordance

PAIRS=['S-P','S-O','S-T','S-R','S-F','S-A','T-P','R-P','R-F','R-Z','H-F','H-O','F-Z','F-O',
       'H0-P0','H0-F0','H0-Z0','H0-H','H0-Hc','H0-O','Hc-Pc','Hc-Fc','Hc-Zc','Hc-H0',
       'Hc-H','Hc-O','F0-Z0','Fc-Zc','H0-F','Hc-F','R0-R','Rc-R','Hc-Rc','F0-F','Fc-F']


def merge():
    mapping=json.loads((PUB/'clusters.json').read_text())
    assert list(map(len,mapping))==[10,10] and set(sum(mapping,[]))==set(range(11))
    width=np.zeros(11)
    tables=[]
    for group in range(2):
        panel={}
        counts=np.zeros(11)
        full=None
        for n,code,size in zip((196,199),mapping,(36,24)):
            with np.load(PUB/f's{n}_{group}.npz') as f:
                for k in ('final','post','order','counts','arms','prediction','policy','offsets','beta','before'):
                    if k in panel:
                        assert np.array_equal(panel[k],f[k])
                    panel[k]=f[k]
                flags=np.concatenate([f['pretransfer'],f['transfer'][:,:,None]],axis=2)
                assert flags.shape[-2:]==(10,size)
                if full is None:
                    full=np.zeros((*flags.shape[:-2],11))
                full[...,code]+=flags.sum(-1)
                counts[code]+=size
        assert counts.sum()==600 and np.array_equal(np.sort(counts),[24,36]+[60]*9)
        panel['new']=100*full/counts
        tables.append(panel)
        width=counts
    assert np.array_equal(tables[0]['arms'],tables[1]['arms'])
    return tables,width


def quality(tables,t,which,layout):
    combined=lambda key:np.concatenate([z[key][t] for z in tables],0)
    mask=combined('counts').any(1)
    scores=combined('new')[:,2,:,layout].mean(-1)
    old=(combined('final').sum(-1)/SIZES).mean(-1)*100
    new=scores[:,1:7]-scores[:,1:2]
    keep=old[:,1:7]-old[:,1:2]
    ret=combined('prediction')
    result=dict(best=float(new.max(1).mean()),
                safe_best=float(np.where(keep>=-1.e-10,new,-np.inf).max(1).mean()))
    for k,name in enumerate(('S','T')):
        policy=combined('policy')[:,k]
        pred=ret[:,1:].mean(1) if not k else ret[:,0]
        actual=new[np.arange(len(new)),policy]
        protected=keep[np.arange(len(new)),policy]
        assert np.allclose(actual,scores[:,which[name]]-scores[:,1])
        result[name]=dict(gain=float(actual.mean()),old=float(protected.mean()),
                          loss=int((protected< -1.e-10).sum()),selected=np.bincount(policy[mask],minlength=6).tolist(),
                          joint=int(((actual>1.e-10)&(protected>=-1.e-10)).sum()),
                          new_sign=concordance(pred[mask,1:,1],new[mask,1:]),
                          old_sign=concordance(pred[mask,1:,0],keep[mask,1:]))
    s,today=combined('policy').T
    delta=scores[:,which['S']]-scores[:,which['T']]
    assert (np.abs(delta[s==today])<1.e-8).all()
    result['switches']={}
    for key,take in [('back_to_P',(s==0)&(today!=0)),('away_from_P',(s!=0)&(today==0)),
                     ('other',(s!=today)&(s!=0)&(today!=0))]:
        result['switches'][key]=dict(count=int(take.sum()),points=float(delta[take].sum()/len(delta)))
    assert np.isclose(sum(z['points'] for z in result['switches'].values()),delta.mean())
    return result


def calculate():
    tables,width=merge()
    arms=tables[0]['arms'].tolist()
    which={k:i for i,k in enumerate(arms)}
    pairs=sorted(set(PAIRS+[name+'-P' for name in arms if name!='P']))
    report=dict(arms=arms,counts=width.astype(int).tolist(),settings=[])
    for t in (0,1):
        old=[old_stats(z['post'][t],z['final'][t],z['order']) for z in tables]
        metrics={k:np.stack([v[k] for v in old]) for k in ('endpoint','all7_post','all7_final',
                  'all7_forget','all7_lost','all7_recovered','first_forget')}
        new=np.stack([z['new'][t].mean(0) for z in tables])
        metrics['new']=new[:,2,:,0]
        metrics['shift']=new[:,2,:,1]
        values={k:m.mean((0,2)).tolist() for k,m in metrics.items()}
        result=dict(average=values,trajectory=new.mean((0,4)).tolist(),
                    quality=[quality(tables,t,which,q) for q in (0,1)],pairs={})
        for key in pairs:
            i,j=[which[a] for a in key.split('-')]
            entry={}
            for metric in ['new','shift','endpoint','all7_forget']:
                panel=metrics[metric]
                d=panel[:,i]-panel[:,j]
                stat=[interval(g) for g in d]
                if metric in ('new','shift'):
                    v=d.mean(0)
                    total=interval(v)
                    loo=(v.sum()-v)/(len(v)-1)
                    total.update(omit_one=[float(loo.min()),float(loo.max())],by_operation=v.tolist())
                    stat.append(total)
                entry[metric]=stat
            entry['path']=(new[:,:,i]-new[:,:,j]).mean((0,3)).tolist()
            result['pairs'][key]=entry
        report['settings'].append(result)
    write_json(PUB/'joint.json',report)
    return report


if __name__=='__main__':
    out=calculate()
    for t,v in enumerate(out['settings']):
        print(t,out['arms'])
        for key in ('new','endpoint','all7_forget'):
            print(key,np.round(v['average'][key],4))
        print(v['quality'][0])
        for name in ('S-P','S-T','S-F','R-P','F-Z','F-P','H-P','H0-P','H0-P0','Hc-P','Hc-H0'):
            q=v['pairs'][name]
            print(name,np.round([a['mean'] for a in q['new']]+q['new'][2]['ci']+[q['shift'][-1]['mean']],4))
