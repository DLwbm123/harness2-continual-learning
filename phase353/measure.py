"""Matched training exposure and training-question resampling, standard library only."""
from statistics import mean
from collections import Counter
from pathlib import Path
import json
ARMS=('n4','Y','U','V')

def exposure(audit,fit):
    by={};ref=audit['Y']['schedule']
    selected={x[1] for x in ref}
    assert len(selected)==86
    for tag in ARMS[1:]:
        plan=audit[tag];order=plan['schedule']
        assert len(order)==len(ref)==768 and all(x[0]==r[0]for x,r in zip(order,ref,strict=True))
        assert all(x[3]==int(x[1]in selected) for x in order)
        assert sum(x[3] for x in order)==plan['shared_exposures']
        count=fit[tag]['commands'];assert count==8*fit[tag]['updates']
        sequence=order[:count]
        assert sum(x[4]for x in sequence)==fit[tag]['tokens']
        ids={x[1]for x in sequence}
        by[tag]=dict(decisions=len(ids),shared_unique=len(ids&selected),shared=sum(x[1]in selected for x in sequence),
                     identical=sum(x[1]==r[1]for x,r in zip(sequence,ref)),
                     parents=[sum(x[0]==i for x in sequence) for i in range(9)])
    return by

def compare(records,fit):
    grouped={};paired={}
    ref={(f,q,r)for f in range(5)for q in range(9 if f==4 else 4)for r in range(8 if f in (0,4)else 4)}
    assert set(records)==set(ARMS)
    for v in records.values():
        assert len(v)==152 and {(x['f'],x['q'],x['r'])for x in v}==ref
    for k in ('A','B','C','D','E','old','outer'):
        def select(x):
            if k=='old':return x['f']<4
            if k=='outer':return x['f']==4 and not x['demo']
            return x['f']=='ABCDE'.index(k)
        data={a:sorted([x for x in rr if select(x)],key=lambda u:(u['f'],u['q'],u['r']))for a,rr in records.items()}
        grouped[k]={a:dict(n=len(rr),**{col:sum(x[col]for x in rr)
                  for col in ('full','clean','wrong','strict','placed','bad','tokens','actions','premature','first_ok','picked')})for a,rr in data.items()}
        def stats(left,right):
            net=[];rooms=Counter();parents=Counter()
            for x,y in zip(left,right,strict=True):
                assert all(x[t]==y[t]for t in ('f','q','r','layout','demo'))
                d=x['clean']-y['clean']
                net.append(d);rooms[x['layout']]+=d;parents[x['f'],x['q']]+=d
            def count(v):
                return dict(net=[v[q] for q in sorted(v)],pos=sum(y>0 for y in v.values()),
                            neg=sum(y<0 for y in v.values()),tie=sum(y==0 for y in v.values()))
            return dict(delta=sum(net),wins=net.count(1),losses=net.count(-1),ties=net.count(0),
                        held=sum(v['clean']for v in right)-net.count(-1),q=count(parents),layouts=count(rooms))
        paired[k]={a+'_'+b:stats(data[a],data[b])for a in ARMS for b in ARMS if a!=b}
    def diff(k,a,b,m='clean'):return grouped[k][a][m]-grouped[k][b][m]
    def score(a):
        return sum(grouped[f][a]['clean']/grouped[f][a]['n']for f in 'ABCD')/4.
    macro={a:score(a)for a in ARMS}

    def wins(a,b):
        n=paired['E'][a+'_'+b]['q']
        return n['pos']-n['neg']
    def helpful(a,b):
        return diff('E',a,b)>=3 and wins(a,b)>=2
    update={t:fit[t]['updates']==96 for t in ARMS[1:]}
    gate=dict()
    gate['budget']=all(update[t]for t in ('U','V','Y'))
    gate['uniform']=gate['budget'] and all(helpful('Y',t) and diff('E','Y',t,'strict')>=-1 and macro['Y']>=macro[t]-.05-1e-10 for t in ('U','V'))
    gate['common']=all(helpful(t,'n4')and diff('E',t,'n4','strict')>=0 for t in ('Y','U','V'))
    return dict(results=grouped,paired=paired,gate=gate,macro=macro,full=update)

def collect():
    from io328 import read,out,weights
    from chain import row
    from receipt import single
    from trace_old import actions
    assert read('sealed')['models']==list(ARMS)
    ids=read('cohort.json')
    rooms=[k.split('/')[0].rsplit('-',1)[-1]for group in ids for k in group]
    demo={x['q']for x in read('cases.json')}
    records={}
    for tag in ARMS:
        runs=[]
        for v in read(out('new'+tag))+read(out('old'+tag)):
            f,q,r=v['f'],v['q'],v['rep']
            loc=ids[f][q].split('/')[0].rsplit('-',1)[-1]
            assert v['fallback']==sum(not a['valid'] for a in v['steps'])
            strict=full=int(v['reward']==1)
            placed=wrong=early=picked=first_ok=0
            if f==4:
                x=row(v);first=single(v)
                strict=x['strict'];placed=x['first_place'];wrong=int(first['placed']==0)
                picked=first['picked'];first_ok=int(first['placed']==1)
            else:early=actions(v)['premature']
            runs.append(dict(f=f,q=q,r=r,layout=rooms.index(loc),demo=int(f==4 and q in demo),
                picked=picked,first_ok=first_ok,actions=v['n'],tokens=v['tokens'],bad=v['fallback'],premature=early,full=full,
                strict=strict,placed=placed,wrong=wrong,clean=int(strict and not v['fallback'])))
        records[tag]=runs

    fit={a:read(Path(weights(a))/'stats.json')for a in ARMS[1:]}
    audit=read(out('audit'))
    budget=read(out('budget'));check(budget,fit)
    return dict(budget=budget,fit=fit,audit=audit,coverage=exposure(audit,fit),records=records,**compare(records,fit))

def check(budget,fit):
    assert set(budget['fits'])==set(ARMS[1:])
    n=min(s['updates']for s in budget['fits'].values())
    u=96 if n==96 else 24 if n>=24 else 0
    assert budget['common']==u
    for tag,b in budget['fits'].items():
        assert b['updates']==len(b['history'])
        assert all(r['rate']==.000025 and r['kl']<=.02 for r in b['history'])
        assert all(r['kl']>.02 for r in b['rejected'])
        if not u:continue
        assert fit[tag]['commands']==u*8 and fit[tag]['updates']==u
        assert fit[tag]['history']==b['history'][:u]

if __name__=='__main__':
    v=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    check(v['budget'],v.get('fit',{}))
    if v['budget']['common']==0:
        print('No common checkpoint');raise SystemExit(0)
    result=compare(v['records'],v['fit'])
    assert all(v[k]==w for k,w in result.items())
    assert exposure(v['audit'],v['fit'])==v['coverage']
    print(result['gate'])
