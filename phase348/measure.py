"""Summarize public training-only probes. No game win flags are available."""
from io328 import *
from statistics import mean
from collections import Counter
from chain import row,agg
from goals import ARMS
from receipt import single,describe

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


def clean_probe(x):
    return {k:sum(u[k] for u in x) for k in ('placed','wrong','bad')}|dict(n=len(x))

def switched(samples,pairs):
    by={}
    for item in samples:by.setdefault(item['idx'],[]).append(item)
    assert len(samples)==2*len(by) and all(len(w)==2 for w in by.values())
    rows=[]
    for edge in pairs:
        for j in range(2):
            x,y=by[edge['a']][j],by[edge['b']][j]
            assert x['key']==y['key'] and not x['alt'] and y['alt']
            rows.append((x['placed'],y['placed']))
    return dict(n=len(rows),source=sum(a for a,b in rows),alternative=sum(b for a,b in rows),
                joint=sum(a*b for a,b in rows),neither=sum(not (a or b) for a,b in rows))

def errorprofile(rows):
    out={}
    for tag in ['shared','added','outside','all']:
        ss=[v for v in rows if tag=='all' or v['part']==tag]
        out[tag]=dict(profile(ss),
                   right=sum(x['first']['placed']==1 for x in ss),
                   wrong=sum(x['first']['placed']==0 for x in ss),
                   censored=sum(x['first']['censored'] for x in ss))
    return out

def test(p,cond,results):
    ok=passes(p['n4'])
    stable=p['I']['delta']>=-2
    fewer=results['I']['outside']['wrong']-results['self']['outside']['wrong']>=3
    by=cond['q']
    transfer=cond['delta']>=4 and by['positive']-by['negative']>=2
    return dict(acquired=ok,stable=stable,fewer=fewer,transfer=transfer,
                advance=bool(ok and stable and fewer and transfer))

def summarize(sel,probe,rolls):
    assert set(probe)==set(rolls)==set(ARMS)
    matched={};holds={};outcomes={}
    for k in ARMS:
        trials=rolls[k]
        assert len(trials)==72 and {(v['q'],v['r']) for v in trials}=={(q,r) for q in range(9) for r in range(8)}
        u=probe[k]['hold']
        assert len(u)==32 and sorted(Counter(v['q'] for v in u).values())==[8]*4
        matched[k]=switched(probe[k]['switch'],sel['items'])
        holds[k]=clean_probe(u)
        outcomes[k]=errorprofile(trials)
    diffs={a:{b:pair(rolls[a],rolls[b]) for b in ARMS if b!=a} for a in ARMS}
    held_pairs={}
    for k in ARMS:
        held_pairs[k]={}
        for ref in ARMS:
            if k==ref:continue
            ds=[]
            for x,y in zip(probe[k]['hold'],probe[ref]['hold'],strict=True):
                assert x['q']==y['q'] and x['idx']==y['idx']
                ds.append((x,x['placed']-y['placed']))
            held_pairs[k][ref]=dict(delta=sum(d for x,d in ds),q=within(ds,'q'),
                wins=sum(d>0 for x,d in ds),losses=sum(d<0 for x,d in ds))
    gate={k:test(diffs[k],held_pairs[k]['I'],{'self':outcomes[k],'I':outcomes['I']}) for k in ('J','G')}
    gate['direction']=matched['G']['joint']>matched['J']['joint'] and holds['G']['placed']>holds['J']['placed']
    return dict(matched=matched,holds=holds,paired=diffs,hold_pairs=held_pairs,results=outcomes,gate=gate)

def collect():
    sel=read(out('selection'))
    assert sel['ready'] and read('sealed')['models']==list(ARMS)
    fit={k:read(Path(weights(k))/'stats.json') for k in ('J','G')}
    seen={v['q'] for v in read('cases.json')}
    additional={v['q'] for v in read('cases.json') if v['new']}
    rooms=[v.split('/')[0].rsplit('-',1)[-1] for v in read('train.json')]
    probe={};runs={};cost={}
    for name in ARMS:
        probe[name]=read(out('probe'+name))
        assert not seen.intersection(v['q'] for v in probe[name]['hold'])
        raw=read(out('test'+name))
        runs[name]=[]
        cost[name]=[sum(ep[k] for ep in raw) for k in ('tries','tokens')]
        for ep in raw:
            q=ep['q']
            label='added' if q in additional else 'shared' if q in seen else 'outside'
            runs[name].append(dict(row(ep),part=label,room=rooms.index(rooms[q]),n=ep['n'],first=single(ep)))
    src=Path('../trial346')
    prior=describe(src,{k:[src/out('test'+k)] for k in ('n4','I')})
    return dict(stage='completed',selection=sel,fit=fit,probe=probe,rollouts=runs,cost=cost,prior=prior,
                **summarize(sel,probe,runs))

if __name__=='__main__':
    z=read(Path(__file__).resolve().parent/'recorded/summary.json')
    if z['stage']=='completed':
        v=summarize(z['selection'],z['probe'],z['rollouts'])
        assert all(z[k]==val for k,val in v.items())
        print(z['gate'],z['holds'])
        for name in ARMS:print(name,v['results'][name]['all'])
    else:print(z['stage'])
