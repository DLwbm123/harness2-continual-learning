"""Summarize public training-only probes. No game win flags are available."""
from io328 import *
from statistics import mean
from collections import Counter
from chain import row,agg
from pairing import ARMS,judge

def profile(rows):
    z=agg(rows)
    z['never_seen']=z['n']-z['first_view']
    z['seen_not_taken']=z['first_view']-z['first_take']
    return z

def within(xs,key):
    by=Counter()
    for u,d in xs:by[u[key]]+=d
    return dict(net=[v for k,v in sorted(by.items())],positive=sum(v>0 for v in by.values()),
                negative=sum(v<0 for v in by.values()),same=sum(v==0 for v in by.values()))

def pair(one,other):
    left=sorted(one,key=lambda u:(u['q'],u['r']))
    right=sorted(other,key=lambda u:(u['q'],u['r']))
    rows=list(zip(left,right,strict=True))
    assert all(all(v[k]==u[k] for k in ('q','r','room','part')) for v,u in rows)
    xs=[(x,x['clean']-y['clean']) for x,y in rows]
    return dict(delta=sum(d for x,d in xs),wins=sum(d>0 for x,d in xs),losses=sum(d<0 for x,d in xs),
                strict=sum(x['strict']-y['strict'] for x,y in rows),
                placed=sum(x['first_place']-y['first_place'] for x,y in rows),
                q=within(xs,'q'),room=within(xs,'room'),seed=within(xs,'r'))

def passes(p):
    a=p['n4']
    return a['delta']>=3 and a['q']['positive']-a['q']['negative']>=2 and a['placed']>=0 and p['M0']['delta']>=0

def summarize(checks,rollouts):
    assert set(rollouts)==set(ARMS)==set(checks)
    results={};probes={}
    for net,rows in rollouts.items():
        assert len(rows)==72 and {(x['q'],x['r']) for x in rows}=={(q,r) for q in range(9) for r in range(8)}
        results[net]={'all':profile(rows)}
        for key in ('shared','added','outside'):
            results[net][key]=profile([x for x in rows if x['part']==key])
        outp=checks[net]
        assert len(outp)==111
        probes[net]={}
        for key in ('selected','other'):
            u=[x for x in outp if x['selected']==(key=='selected')]
            probes[net][key]={k:sum(x[k] for x in u) for k in ('count','best','allowed','bad','prior')}
            probes[net][key]['states']=len(u)
    pairs={k:{j:pair(rollouts[k],rollouts[j]) for j in ARMS if k!=j} for k in ARMS}
    gate={k:passes(pairs[k]) for k in ('F','P')}
    return dict(results=results,probes=probes,paired=pairs,gate=gate)

def collect():
    z=read(out('decision'))
    for x in z['comparisons']:
        assert all(x[k]==v for k,v in judge(x['probes']).items())
    if not z['ready']:return dict(stage='insufficient_advantages',decision=z)
    summary=read(out('encoding'))
    if not summary['ready']:return dict(stage='insufficient_tokens',decision=z,encoding=summary)
    chosen={x['idx'] for x in summary['stats']}
    training={k:read(Path(weights(k))/'stats.json') for k in ('F','P')}
    all_q=read('train.json')
    rooms=[t.split('/')[0].rsplit('-',1)[-1] for t in all_q]
    states=read('cases.json')
    old={x['q'] for x in states if not x['new']}
    added={x['q'] for x in states if x['new']}
    assert not old.intersection(added) and [len(x) for x in (old,added)]==[2,3]
    original={v['row']['idx']:v['row']['other'] for v in read(out('raw'))['items']}
    probes={};runs={};cost={}
    for name in ARMS:
        probes[name]=[]
        src=read(out('probe'+name))
        for x,vs in zip(states,src['actions'],strict=True):
            i=x['idx']
            assert len(vs)==4
            probes[name].append(dict(idx=i,q=x['q'],selected=i in chosen,side=x['side'],count=4,
                bad=vs.count(None),best=vs.count(x['best']),allowed=sum(v in x['accepted'] for v in vs),
                prior=vs.count(original[i]) if i in original else 0))
        data=read(out('test'+name))
        cost[name]=dict(probe=src['cost'],play=[sum(ep[k] for ep in data) for k in ('tries','tokens')])
        runs[name]=[]
        for ep in data:
            q=ep['q']
            part='added' if q in added else 'shared' if q in old else 'outside'
            runs[name].append(dict(row(ep),part=part,room=rooms.index(rooms[q]),n=ep['n']))
    return dict(stage='completed',decision=z,encoding=summary,fit=training,checks=probes,rollouts=runs,cost=cost,
                **summarize(probes,runs))
