"""Use cross-stream payoff, strict per-problem budget and fractional tie breaking."""
from collections import Counter
from statistics import mean
from math import fsum
from pathlib import Path
import json

ARMS='MFCOHU'
METRICS=('I','transfer01','transfer10','magnitude','same','both_zero','one_zero','reverse',
         'truncated','I_clean','gain0','gain1','opportunity')

def allocate(scores):
    if not scores:return []
    quant=[round(x,12) for x in scores]
    k=(len(scores)+2)//3
    split=sorted(quant,reverse=True)[k-1]
    share=(k-sum(x>split for x in quant))/quant.count(split)
    w=[1. if x>split else share if x==split else 0. for x in quant]
    assert 0<share<=1 and abs(fsum(w)-k)<1.e-9
    return w

def sign(x):return int(x>0)-int(x<0)

def measure(entry,seq):
    delta=[]
    bad=False
    for h in (0,1):
        x,y=[seq[h,k] for k in (0,1)]
        assert entry['available']==[x['o'],y['o']]
        usable=min(x['usable'],y['usable'])
        bad|=usable<3
        delta.append(round(fsum(w*(b-a) for w,a,b in zip((1.,.9,.81)[:usable],
                          x['gain'][:usable],y['gain'][:usable],strict=True)),12))
    a,b=delta
    return dict(I=a*b,transfer01=sign(a)*b,transfer10=sign(b)*a,magnitude=(abs(a)+abs(b))/2,
                same=int(a*b>0),both_zero=int(a==b==0),one_zero=int((a==0)!=(b==0)),
                reverse=int(a*b<0),truncated=int(bad),I_clean=0. if bad else a*b,
                gain0=a,gain1=b,opportunity=entry['scores']['O'])

def summarize(index,rows,seq):
    signals=[measure(r,{(h,k):seq[tuple(r['key']),h,k] for h in (0,1) for k in (0,1)}) for r in rows]
    budget=(len(rows)+2)//3
    choices={a:allocate([r['scores'][a] for r in rows]) for a in ARMS}
    def rate(w,k):
        return fsum(y*z[k] for y,z in zip(w,signals,strict=True))/budget if budget else 0.
    metrics={a:{k:rate(w,k) for k in METRICS} for a,w in choices.items()}
    different={a:.5*fsum(abs(x-y) for x,y in zip(w,choices['M'],strict=True)) for a,w in choices.items()}
    return dict(scene=index,stage=index//4,n=len(rows),budget=budget,different=different,results=metrics,
                all={k:fsum(z[k] for z in signals) for k in METRICS})

def analyze(raw):
    seq={((r['scene'],r['rank']),r['h'],r['cmd']):r for r in raw['follow']}
    assert len(seq)==len(raw['follow'])
    scenes=[]
    for r in raw['history'][2:]:
        for s in r['scenes']:
            rows=[entry for entry in r['ranking'] if entry['key'][0]==s]
            assert all(set(item['scores'])==set(ARMS) for item in rows)
            scenes.append(summarize(s,rows,seq))
    assert len(scenes)==14 and 4*sum(s['n'] for s in scenes)==len(seq)
    positive=[s for s in scenes if s['budget']]
    def average(group):
        if not group:return None
        return {a:{key:mean(s['results'][a][key] for s in group) for key in METRICS} for a in ARMS}
    overall=average(scenes)
    out={}
    eps=1.e-12
    layout={int(k):v for k,v in raw['layout'].items()}
    for a in ARMS[1:]:
        def d(v,key='I'):return v['M'][key]-v[a][key]
        def effect(group):return d(average(group))
        delta=[d(s['results']) for s in scenes]
        out[a]=dict(gain={k:d(overall,k) for k in METRICS},
                    by_family={j:effect([s for s in scenes if s['stage']==j]) for j in range(2,6)},
                    pos=sum(x>eps for x in delta),neg=sum(x< -eps for x in delta),
                    omit_scene=[effect([s for s in scenes if s!=u]) for u in scenes],
                    omit_family={j:effect([s for s in scenes if s['stage']!=j]) for j in range(2,6)},
                    omit_layout={room:effect([s for s in scenes if layout[s['scene']]!=room])
                                 for room in sorted(set(layout[s['scene']] for s in scenes))},
                    changed_mass=fsum(s['different'][a] for s in scenes))
    main=out['O']
    checks=dict(exceeds={a:out[a]['gain']['I']>eps for a in 'UFOH'},
                omit_scene=min(main['omit_scene'])>eps,omit_family=min(main['omit_family'].values())>=-eps,
                spread=main['pos']>=3 and sum(x>eps for x in main['by_family'].values())>=2,
                direction=min(main['gain'][k] for k in ('transfer01','transfer10'))>eps,
                truncation=main['gain']['I_clean']>eps,updated=out['F']['changed_mass']>eps)
    ok=all(checks['exceeds'].values()) and all(v for k,v in checks.items() if k!='exceeds')
    return dict(pass_practice=ok,checks=checks,
                counts=dict(scenes=len(scenes),nonempty=len(positive),positions=len(seq)//4,
                            budget=sum(r['budget'] for r in scenes),events={k:fsum(r['all'][k] for r in scenes) for k in METRICS}),
                overall=overall,nonempty=average(positive),relative=out,scenes=scenes)

if __name__=='__main__':
    folder=Path(__file__).resolve().parent/'recorded'
    out=analyze(json.loads((folder/'summary.json').read_text()))
    (folder/'comparison.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print(out['pass_practice'],out['checks'])
