"""Summarize public training-only probes. No game win flags are available."""
from io328 import *
from statistics import mean
from collections import Counter
from chain import row,agg
from transitions import ARMS,behavior,groups,edge_scores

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


def passes(v):
    return v['delta']>=3 and v['q']['positive']-v['q']['negative']>=2 and v['placed']>=0 and v['strict']>=0

def summarize(warm,checks,rollouts):
    assert set(checks)==set(rollouts)==set(ARMS)
    pre={k:dict(groups=groups(x['states']),same=sum(v['same'] for v in x['states']))
         for k,x in warm['observed'].items()}
    results={};probes={}
    for net in ARMS:
        rows=rollouts[net]
        assert len(rows)==72 and {(x['q'],x['r']) for x in rows}=={(q,r) for q in range(9) for r in range(8)}
        results[net]={'all':profile(rows)}
        for key in ('shared','added','outside'):
            results[net][key]=profile([x for x in rows if x['part']==key])
        st=checks[net]
        assert len(st['states'])==111 and len(st['edges'])==43
        for t in st['edges']:
            assert len(t['both'])==4 and t['both']==[x*y for x,y in zip(t['a'],t['b'],strict=True)]
        probes[net]=dict(groups=groups(st['states']),edges=edge_scores(st['edges']))
    pairs={k:{j:pair(rollouts[k],rollouts[j]) for j in ARMS if k!=j} for k in ARMS}
    gate={k:passes(pairs[k]['n4']) for k in ('I','X')}
    return dict(pre=pre,results=results,probes=probes,paired=pairs,gate=gate)

def collect():
    assert read('sealed')['models']==list(ARMS)
    corpus=read(out('coverage'))
    fit={k:read(Path(weights(k))/'stats.json') for k in ('I','X')}
    cases=read('cases.json')
    edges=read('edges.json')
    seen={v['q'] for v in cases}
    new={v['q'] for v in cases if v['new']}
    assert len(seen)==5 and len(new)==3
    rooms=[v.split('/')[0].rsplit('-',1)[-1] for v in read('train.json')]
    checks={};runs={};cost={}
    for name in ARMS:
        src=read(out('probe'+name))
        checks[name]=behavior(cases,edges,src['choices'])
        raw=read(out('test'+name))
        runs[name]=[]
        cost[name]=dict(probe=src['cost'],play=[sum(ep[k] for ep in raw) for k in ('tries','tokens')])
        for ep in raw:
            q=ep['q']
            part='added' if q in new else 'shared' if q in seen else 'outside'
            runs[name].append(dict(row(ep),part=part,room=rooms.index(rooms[q]),n=ep['n']))
    return dict(coverage=corpus,fit=fit,checks=checks,rollouts=runs,cost=cost,**summarize(corpus,checks,runs))

if __name__=='__main__':
    z=read(Path(__file__).resolve().parent/'recorded/summary.json')
    u=summarize(z['coverage'],z['checks'],z['rollouts'])
    assert all(z[k]==v for k,v in u.items())
    print(u['gate'])
    for net in ARMS:
        print(net,u['probes'][net]['edges']['all'],u['results'][net]['all'])
