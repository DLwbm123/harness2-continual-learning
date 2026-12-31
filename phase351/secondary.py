"""Descriptive breakdown of the sealed training-only rollouts. Never used to select a model."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from statistics import mean
import json

def signs(net):
    nz=[x for x in net if x]
    if not nz:return 1.
    return sum(abs(sum(t*k for t,k in zip(v,nz,strict=True)))>=abs(sum(nz))
               for v in product((-1,1),repeat=len(nz)))/(2**len(nz))

def paired(summary):
    result={}
    for right in ('S4','G4','Y','H4','n4'):
        a=summary['paired']['E']['L4_'+right]
        b=summary['results']['E']
        diff=b['L4']['strict']-b[right]['strict']
        good=b['L4']['clean']-b[right]['clean']
        assert good==a['delta']
        fallback=(b['L4']['strict']-b['L4']['clean'])-(b[right]['strict']-b[right]['clean'])
        assert good==diff-fallback
        result[right]=dict(clean=good,strict=diff,via_fallback=fallback,
                          q_flip=signs(a['q']['net']),layout_flip=signs(a['layouts']['net']))
    return result

def first_return(ep):
    g=ep['goal'].strip().rstrip(' .!').split()
    word,dest=g[g.index('two')+1],g[-1]
    item=source=None
    for s in ep['steps']:
        if not s['valid']:break
        a=s['act'].split()
        if a[0]=='take':
            item=tuple(a[1:3])if a[1]==word else None
            source=tuple(a[-2:])if 'from' in a else None
        if a[0]in ('move','put') and item and tuple(a[1:3])==item:
            return int(a[-2]!=dest and source==tuple(a[-2:]))
    return 0

def summaries(items):
    from chain import row
    from receipt import single
    # Counts before a first random fallback, except the two strict and full indicators.
    def describe(ep):
        z=row(ep);a=single(ep)
        g=ep['goal'].strip().rstrip(' .!').split()
        word,dst=g[g.index('two')+1],g[-1]
        held=None;visit='none'
        for s in ep['steps']:
            if not s['valid']:break
            w=s['act'].split()
            if w[0]=='take':held=tuple(w[1:3])if w[1]==word else None
            elif w[0]in ('move','put'):
                if held:break
            elif held and w[0]=='go'and w[-2]==dst:
                offers=[v.split()for v in (s['after']or [])]
                ready=any(c[0]in ('move','put')and tuple(c[1:3])==held and c[-2:]==w[-2:]for c in offers)
                closed=any(c[0]=='open'and c[-2:]==w[-2:]for c in offers)
                visit='ready'if ready else'closed'if closed else'other'
                break
        return dict(clean=z['clean'],strict=z['strict'],used=int(z['bad']>0),first=a['picked'],
                   returned=first_return(ep),good=int(a['placed']==1),wrong=int(a['placed']==0),raw=int(z['v']==1),
                   mismatch=int((z['v']==1)!=z['strict']),ready=int(visit=='ready'),closed=int(visit=='closed'),
                   ready_ok=int(visit=='ready'and a['placed']==1),closed_ok=int(visit=='closed'and a['placed']==1),
                   bad_holding=z['bad_holding'],bad_before=z['bad_before'],censored=a['censored'])
    values=[describe(x)for x in items]
    return dict(n=len(items),**{k:sum(x[k]for x in values)for k in values[0]})

def run():
    from measure import ARMS,TRAIN,training_data
    from io328 import read,out
    assert Path('guard.exit').read_text().strip()=='0'
    ref=read(out('report'))
    demo={v['q']for v in read('cases.json')}
    training={k:[summaries(read(training_data(k,j)))for j in range(1,5)]for k in TRAIN}
    checks={}
    for tag in ARMS:
        episodes=read(out('new'+tag))
        checks[tag]={'all':summaries(episodes),'shown':summaries([e for e in episodes if e['q']in demo]),
                     'other':summaries([e for e in episodes if e['q']not in demo])}
        for k in ('clean','strict','wrong'):
            assert checks[tag]['all'][k]==ref['results']['E'][tag][k]
        assert checks[tag]['all']['good']==ref['results']['E'][tag]['first_ok']
    return dict(batches=training,panel=checks,comparison=paired(ref))
if __name__=='__main__':
    src=Path(__file__).resolve().parent/'recorded'
    a=json.loads((src/'summary.json').read_text())
    b=json.loads((src/'secondary.json').read_text())
    assert b['comparison']==paired(a)
    print(b['comparison'])
