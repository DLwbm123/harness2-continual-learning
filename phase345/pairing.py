"""Compare a proposed action with what the unassisted policy would do at that same history."""
from io328 import *
from collections import Counter

NSEED=3
STEPS=6
ARMS=('n4','M0','F','P')

def states():
    from ledger import progress
    examples=[x for x in read('chosen.json') if 'M' in x['members']]
    ids=read('train.json')
    layout=[s.split('/')[0].rsplit('-',1)[1] for s in ids]
    same=set(map(int,read(out('selection'))['C']['by_parent']))
    assert len(ids)==9 and len(examples)==12 and len(set(layout))==4
    by={}
    for k,x in enumerate(examples):
        q=x['q']
        g=x['goal'].lower().strip(' .!').split()
        word=g[g.index('two')+1]
        dst=g[-1]
        path=x['path']
        assert progress(path,word,dst)['strict']
        for t,s in enumerate(path):
            prefix=path[:t]
            key=q,tuple(v['act'] for v in prefix)
            z=by.setdefault(key,dict(idx=len(by),q=q,room=layout.index(layout[q]),new=q not in same,
                word=word,dst=dst,side=int(t>=x['split']),goal=x['goal'],prefix=prefix,
                accepted=[],menu=s['menu'],best=None,remaining=100))
            assert (z['prefix'],z['menu'],z['goal'],z['side'])==(prefix,s['menu'],x['goal'],int(t>=x['split']))
            cmd=s['act']
            if cmd not in z['accepted']:z['accepted'].append(cmd)
            if len(path)-t<z['remaining']:
                z.update(best=cmd,remaining=len(path)-t)
    assert len(by)==111 and sum(len(x['accepted']) for x in by.values())==118
    assert len({x['q'] for x in by.values()})==5
    return list(by.values())

def alternative(x,seq):
    ok=[z for z in seq if z['a'] and z.get('y') and z['a'] not in x['accepted']]
    if not ok:return None
    counts=Counter(z['a'] for z in ok)
    return max(ok,key=lambda z:counts[z['a']])

def judge(d):
    assert len(d)==NSEED and all(len(e['v'])==2 for e in d)
    assert all(len(w)==STEPS and all(v in (0.,.25,.5,.75,1.) for v in w) for e in d for w in e['v'])
    units=[int(4*(sum(e['v'][0])-sum(e['v'][1]))) for e in d]
    delta=sum(units)/(4*STEPS*NSEED)
    keep=(min(units)>=0 and sum(x>0 for x in units)>=2 and sum(units)>=NSEED)
    back=(max(units)<=0 and sum(x<0 for x in units)>=2 and sum(units)<=-NSEED)
    return dict(units=units,delta=delta,keep=keep,reverse=back,
                invalid=sum(bool(e['invalid']) for e in d),
                endpoint=[e['v'][0][-1]-e['v'][1][-1] for e in d])

def enough(rows):
    return len(rows)>=6 and len({x['q'] for x in rows})>=3 and len({x['room'] for x in rows})>=2 and any(x['new'] for x in rows)

def audit(panel,replies,compares,items):
    assert len(panel)==len(replies)==111
    assert len(compares)==sum(bool(alternative(x,r)) for x,r in zip(panel,replies,strict=True))
    assert len(items)==sum(x['keep'] for x in compares)
    return dict(states=len(panel),choices=sum(len(w) for w in replies),
        invalid=sum(not z['a'] for a in replies for z in a),
        unaligned=sum(bool(z['a']) and not z['y'] for a in replies for z in a),
        proposed=sum(z['a']==x['best'] for x,a in zip(panel,replies,strict=True) for z in a),
        alternative=len(compares),retained=len(items),reverse=sum(v['reverse'] for v in compares),
        tied=sum(not any(v['units']) for v in compares),
        parents=len({v['q'] for v in items}),rooms=len({v['room'] for v in items}),
        extra=sum(x['new'] for x in items),after=sum(x['side'] for x in items),
        ready=enough(items),comparisons=compares)
