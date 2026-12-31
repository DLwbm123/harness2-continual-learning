"""Anonymized paired outcomes. Never imported by adaptation or rollout modules."""
from statistics import mean
from collections import Counter
from pathlib import Path
import json

def compare(rows):
    names=['n4','R4','C4','I0','I4']
    by={(x['panel'],x['net'],x['q'],x['r']):x for x in rows}
    assert len(by)==len(rows)==285
    outcomes={};contrasts={}
    for panel,n in [('A',10),('E',9)]:
        keys=[(q,r) for q in range(n) for r in range(3)]
        runs={tag:[by[panel,tag,q,j] for q,j in keys] for tag in names}
        for i in range(len(keys)):
            assert len({v[i]['layout'] for v in runs.values()})==1
        def summary(rr):
            return dict(n=len(rr),wins=sum(x['win'] for x in rr),
               clean=sum(x['clean'] for x in rr),rescued=sum(x['repairs']>0 for x in rr),
               repairs=sum(x['repairs'] for x in rr),actions=sum(x['n'] for x in rr),
               trials=[sum(x['win'] for x in rr if x['r']==j) for j in range(3)],
               majority=sum(sum(x['win'] for x in rr if x['q']==q)>=2 for q in range(n)),
               took_one=sum(x['took']>=1 for x in rr),took_two=sum(x['took']==2 for x in rr),
               put_one=sum(x['put']>=1 for x in rr),put_two=sum(x['put']==2 for x in rr))
        outcomes[panel]={k:summary(rr) for k,rr in runs.items()}
        def pair(lhs,rhs):
            a,b=runs[lhs],runs[rhs]
            d=[x['win']-y['win'] for x,y in zip(a,b)]
            def split(col):
                vs=[sum(t for t,x in zip(d,a) if x[col]==key) for key in sorted({x[col] for x in a})]
                return dict(positive=sum(z>0 for z in vs),negative=sum(z<0 for z in vs),
                            tie=vs.count(0),net=vs)
            known=sum(x['win'] for x in b)
            return dict(delta=sum(d),wins=d.count(1),losses=d.count(-1),ties=d.count(0),
                    clean=sum(x['clean']-y['clean'] for x,y in zip(a,b)),initial=known,
                    held=known-d.count(-1),q=split('q'),layout=split('layout'),r=split('r'))
        contrasts[panel]={a+'_'+b:pair(a,b) for a in names for b in names if a!=b}
    def gain(name,b):
        e=contrasts['E'][name+'_'+b]
        return e['delta']>=3 and e['q']['positive']-e['q']['negative']>=2
    def retain(name,b):return contrasts['A'][name+'_'+b]['delta']>=-1
    gate={b:gain('I4',b) and retain('I4',b) for b in ('R4','C4')}
    gate['start']=contrasts['E']['I4_n4']['delta']>0 and retain('I4','n4')
    gate['continue']=all(gate.values())
    gate['direct']=gain('I0','n4') and retain('I0','n4')
    return dict(results=outcomes,paired=contrasts,gate=gate)

def summarize():
    from io328 import read,out,weights
    from ending import public
    stats=lambda k:read(Path(weights(k))/'stats.json')
    train={}
    for j in range(1,5):
        for a in 'RCI':
            key=a+str(j)
            root=Path('.') if a=='I' else Path('../trial344')
            data=read(root/out('group'+key))
            assert len(data)==36
            s=read(root/weights(key)/'stats.json')
            train[key]=dict(v=mean(e['reward'] for e in data),full=sum(e['reward']==1 for e in data),
                    attempts=sum(e['tries'] for e in data),calls=sum(e['n'] for e in data),
                    fallback=sum(e['fallback'] for e in data),unaligned=sum(e['unaligned'] for e in data),
                    **{k:s[k] for k in ('tokens','active','update','mean_kl','norm','change_norm','changed_tensors')})
    z=read(out('grade'))
    return dict(stage='completed',offline=stats('I0'),training=train,ending=public(Path('.')),**z,**compare(z['rows']))

if __name__=='__main__':
    z=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    summary=compare(z['rows'])
    assert all(z[k]==v for k,v in summary.items())
    print(json.dumps(dict(gate=z['gate'],results=z['results']),indent=2))
