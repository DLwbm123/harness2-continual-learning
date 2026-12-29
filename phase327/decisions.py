"""Two independent measured progress contrasts. No model imports or outcome labels."""
from collections import Counter
from math import fsum,isfinite

ARMS='BRCN'
DISCOUNT=(1.,.9,.81,.729)
EPS=1.e-8

def progress(g,n=4):
    assert len(g)==4 and 0<=n<=4 and all(isfinite(v) and 0<=v<=1 for v in g)
    return fsum(w*v for w,v in zip(DISCOUNT[:n],g[:n],strict=True))

def decision(rows):
    assert len(rows)==4 and all(len(x['gain'])==3 and x['usable'] in range(4) for x in rows)
    assert all(r['cmd']==k%2 for k,r in enumerate(rows))
    assert all(rows[k]['first']==rows[k+2]['first'] for k in range(2))
    cut=any(r['usable']<3 for r in rows)
    vals=[progress([r['first'],*r['gain']]) for r in rows]
    delta=[vals[i+1]-vals[i] for i in (0,2)]
    if cut:kind='cut'
    elif min(map(abs,delta))<=EPS:kind='tie'
    elif max(delta)<0:kind='keep'
    elif min(delta)>0:kind='switch'
    else:kind='opposite'
    weight=min(map(abs,delta)) if kind in ('keep','switch') else 0.
    return dict(d=delta,case=kind,w=weight,prefer=int(kind=='switch') if weight else None,
                first_diff=rows[1]['first']-rows[0]['first'])

def describe(examples):
    counts=Counter(x['case'] for x in examples)
    selected=[x for x in examples if x['w']>0]
    n=len(selected)
    parents=len({x['scene'] for x in selected})
    room_count=len({x['room'] for x in selected})
    tests=dict(pairs=n>=12,parents=parents>=6,rooms=room_count>=4,
               keep=counts['keep']>=3,switch=counts['switch']>=3)
    return dict(counts=counts,selected=n,parents=parents,rooms=room_count,checks=tests,admitted=all(tests.values()))

def work(n,side,h):
    assert h in (0,1) and side in (0,1)
    return [i for i in range(n) if (i+h)%2==side]

def schedule(n,side,h):
    return [(i,k) for i in work(n,side,h) for k in (0,1)]
