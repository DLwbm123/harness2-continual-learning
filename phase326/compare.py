"""Paired task success, independent original-action repeat and sensitivity to room and family."""
from random import Random
from collections import defaultdict
from statistics import mean
from pathlib import Path
import json

def summary(a,b,ids):
    d=[a[i]-b[i] for i in ids]
    return dict(n=len(ids),left=sum(a[i] for i in ids),right=sum(b[i] for i in ids),net=sum(d),
                gain=d.count(1),loss=d.count(-1),pp=100*sum(d)/len(d) if d else None)

def interval(rows,ids,d,by_family,reps):
    if not ids or not reps:return None
    rng=Random(32642+int(not by_family))
    groups=defaultdict(list)
    for i,v in zip(ids,d,strict=True):groups[rows[i]['stage' if by_family else 'layout']].append(v)
    buckets=list(groups.values())
    est=[]
    for _ in range(reps):
        if by_family:sample=[rng.choice(g) for g in buckets for _ in g]
        else:sample=[v for _ in buckets for v in rng.choice(buckets)]
        est.append(100*sum(sample)/len(sample))
    est.sort()
    return [est[max(0,int(reps*.025)-1)],est[int(reps*.975)-1]]

def pair(a,b,ids,rows,reps=0):
    runs=[summary(x,y,ids) for x,y in zip(a,b,strict=True)]
    flat=lambda m:[x[i] for x in m for i in ids]
    both=summary(flat(a),flat(b),list(range(2*len(ids))))
    delta=[tuple(a[h][i]-b[h][i] for h in (0,1)) for i in ids]
    d=[mean(x) for x in delta]
    by={}
    omit={}
    for j in range(6):
        changes=[sum(x) for i,x in zip(ids,delta,strict=True) if rows[i]['stage']==j]
        by[j]=[len(changes),sum(changes)]
        omit[j]=both['net']-sum(changes)
    return dict(streams=runs,pooled=both,stable_gain=delta.count((1,1)),stable_loss=delta.count((-1,-1)),
                opposite=sum(x*y<0 for x,y in delta),family=by,omit=omit,
                family_interval=interval(rows,ids,d,True,reps),layout_interval=interval(rows,ids,d,False,reps))

def analyze(raw,reps=10000):
    rows=raw['decisions']
    ids=list(range(40))
    assert [r['uid'] for r in rows]==ids
    grades={(r['arm'],r['h'],r['uid']):r['win'] for r in raw['grades']}
    assert len(grades)==len(raw['grades'])==240 and set(grades.values())<={0,1}
    arm={k:[[grades[k,h,i] for i in ids] for h in (0,1)] for k in 'UVD'}
    groups={key:[i for i in ids if rows[i]['difference'] in usable] for key,usable in {
        'any':(-1,1),'switch':(1,),'retain':(-1,),'none':(0,)}.items()}
    def action(ref,prefer):
        return [[arm['V' if rows[i]['difference']==prefer else ref][h][i] for i in ids] for h in (0,1)]
    tests={}
    for r in 'UD':
        high=action(r,1)
        low=action(r,-1)
        tests[r]=dict(direction=pair(high,low,groups['any'],rows,reps),
                      change=pair(high,arm[r],ids,rows,reps),
                      switch=pair(high,arm[r],groups['switch'],rows),
                      retain=pair(high,low,groups['retain'],rows))
        arm['X'+r]=high
    sham={k:pair(arm['U'],arm['D'],g,rows) for k,g in {**groups,'all':ids}.items()}
    raw_v=pair(arm['V'],arm['U'],ids,rows)
    none=pair(arm['V'],arm['U'],groups['none'],rows)
    stats={k:dict(streams=list(map(sum,m)),correct=sum(map(sum,m)),
                  unstable=sum(x!=y for x,y in zip(*m,strict=True))) for k,m in arm.items()}
    main=tests['U']['change']
    checks=dict(coverage=len(groups['any'])>=10 and len(groups['switch'])>=5,
                directed=all(s['net']>0 for test in tests.values() for p in ('direction','change')
                             for s in test[p]['streams']),
                repeat=all(x['net']>abs(y['net']) for x,y in zip(tests['U']['direction']['streams'],
                                                                 sham['any']['streams'],strict=True)),
                stable=main['stable_gain']>=2,omit=min(main['omit'].values())>=0)
    return dict(pass_signal=all(checks.values()),checks=checks,counts={k:len(g) for k,g in groups.items()},
                totals=stats,relative=tests,repeat=sham,raw_alternate=raw_v,unchanged=none)

if __name__=='__main__':
    root=Path(__file__).resolve().parent/'recorded'
    ans=analyze(json.loads((root/'summary.json').read_text()))
    (root/'comparison.json').write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
    print(ans['pass_signal'],ans['checks'],ans['counts'])
