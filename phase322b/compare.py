"""Stratified matched contrasts, with all sampling probabilities set before replay."""
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean
from math import fsum,isclose
import json

NAMES=('U','E','S','K','PE','PS','PK','L','OL','OK','PL','F')
COMPARE=('PK-PS','PK-U','PK-K','PK-S','PK-E','PK-PE','PK-OL','PK-OK','PK-PL',
         'K-S','K-U','L-U','E-U','S-U','PS-U','OL-U','OK-U','PL-U','PE-U',
         'K-L','OK-OL','PL-OL','PK-L','PK-F','K-F','F-U','L-F')
EPS=1.e-10

def ids(desc):return dict(zip(NAMES,desc[0],strict=True))
def layer(desc):
    p=ids(desc)
    return int(p['PK']!=p['PS'])

def validate(groups):
    """Independent replay of the residual and old two-vote gate using anonymized summaries."""
    prior=defaultdict(lambda:defaultdict(list))
    raw=defaultdict(list)
    for stage in range(1,6):
        updates=[]
        for g in groups:
            if g['family']!=stage:continue
            past=defaultdict(list)
            assert sum(n for desc,n in g['hist'])==g['n']
            for d,n in g['hist']:
                _,obs,c,verb,margins,verdict,*_=d
                p=ids(d)
                for i,arm in enumerate('ESKL'):
                    name=arm,verb,c//2
                    recent=prior[name]
                    shift=fsum(mean(v) for v in recent.values())/(1+len(recent))
                    value=margins[i]+shift
                    choice=int(value>1.e-12)-int(value< -1.e-12)
                    assert choice==verdict[i] and p['P'+arm]==(p[arm] if choice==1 else 0)
                    if arm in 'KL':
                        votes=raw[arm,c]
                        yes=sum(v>0 for v in votes)>=2 and sum(votes)>0
                        assert p['O'+arm]==(p[arm] if yes else 0)
                    if g['role']=='A' and p[arm]:
                        effect=obs[p[arm]]-obs[0]
                        updates.append((name,g['layout'],[effect-margins[i]]*n))
                        past[arm,c].extend([effect]*n)
            for name,changes in past.items():
                updates.append((name,None,Fraction(sum(changes),len(changes))))
        for name,room,v in updates:
            if room is None:raw[name].append(v)
            else:prior[name][room].extend(v)

def change(l,r,op,paths,reset):
    if l==r:return 0.,False
    if paths is None:return float(op[l]-op[r]),False
    a,b=paths[l],paths[r]
    t=min(a[0],b[0])
    d=fsum(w*(a[i+1]-b[i+1]) for i,w in enumerate((1,.9,.81)) if i<t)
    return (0. if reset and t<3 else d),t<3

def scene(g,streams=None,reset=False):
    counts=Counter()
    sizes=Counter()
    for d,n in g['hist']:
        p=ids(d)
        sizes[layer(d)]+=n
        counts.update(n=n,accepted=n*int(p['PK']!=0),rejected=n*int(p['PK']==0!=p['K']),
                      K_S=n*int(p['K']!=p['S']),K_U=n*int(p['K']!=0),PK_PS=n*layer(d),
                      restore=n*int(p['K']==0!=p['S']),tied=n*int(d[7]>1),zero=n*d[8])
    assert counts['K_U']==counts['accepted']+counts['rejected']
    base=counts['n']
    trial=defaultdict(float)
    flips=defaultdict(Counter)
    if streams is None:
        items=[(d,None,n) for d,n in g['hist']]
    else:
        draw=Counter(layer(d) for d,_ in g['sampled'])
        assert len(g['sampled'])==min(12,base) and set(draw)==set(sizes)
        items=[(d,s[b],sizes[layer(d)]/draw[layer(d)]/len(streams)) for d,s in g['sampled'] for b in streams]
        counts['measured']=len(g['sampled'])
        counts['measured_different']=draw[1]
    assert isclose(fsum(v for _,_,v in items),float(base),abs_tol=1e-10)
    for d,paths,weight in items:
        p=ids(d)
        for tag in COMPARE:
            a,b=tag.split('-')
            delta,cut=change(p[a],p[b],d[1],paths,reset)
            trial[tag]+=weight*delta/base
            flips[tag]['cut']+=int(cut)*(int(weight) if paths is None else 1)
            flips[tag]['pos' if delta>EPS else 'neg' if delta< -EPS else 'tie']+=int(weight) if paths is None else 1
    for tag in COMPARE:trial.setdefault(tag,0.)
    trial['PK-random']=trial['PK-U']-counts['accepted']/max(1,counts['K_U'])*trial['K-U']
    return dict(scene=g['scene'],family=g['family'],layout=g['layout'],fresh=g['fresh'],
                counts=counts,score=trial,flips=flips)

def avg(values):
    data=list(values)
    return mean(data) if data else 0.

def metrics(gs,streams=None,reset=False):
    rows=[scene(g,streams,reset) for g in gs]
    ok=[r for r in rows if r['counts']['n']]
    result={}
    for tag in (*COMPARE,'PK-random'):
        def value(seq):return avg(r['score'][tag] for r in seq)
        z=dict(mean=value(ok),with_empty=value(rows),fresh_only=value(r for r in ok if r['fresh']),
               positive_scenes=sum(r['score'][tag]>EPS for r in ok))
        for field in ('scene','family','layout'):
            labels=sorted({r[field] for r in ok})
            z['by_'+field]={h:value(r for r in ok if r[field]==h) for h in labels}
            z['omit_'+field]={h:value(r for r in ok if r[field]!=h) for h in labels}
        if tag!='PK-random':z['flips']=sum((r['flips'][tag] for r in ok),Counter())
        result[tag]=z
    return dict(active=len(ok),counts=sum((r['counts'] for r in rows),Counter()),scores=result)

def compare(data):
    assert tuple(data['order'])==NAMES
    groups=data['groups']
    a=[g for g in groups if g['role']=='A']
    b=[g for g in groups if g['role']=='B']
    assert sorted(g['scene'] for g in b)==list(range(16)) and len(a)==20
    assert not {g['layout'] for g in a}&{g['layout'] for g in b}
    validate(groups)
    points=metrics(b,[0,1])
    robust=metrics(b,[0,1],True)
    streams=[metrics(b,[s]) for s in [0,1]]
    core=points['scores']['PK-PS']
    gate={'both':all(s['scores']['PK-PS']['mean']>EPS for s in streams),
          'spread':core['positive_scenes']>=3 and sum(v>EPS for v in core['by_family'].values())>=2,
          'omit_one':min(core['omit_scene'].values(),default=0.)>EPS,
          'censor':robust['scores']['PK-PS']['mean']>EPS,
          'active':all(points['counts'].get(k,0)>0 for k in ('K_S','accepted','rejected'))}
    for t in ('K','S','U','E','PE','random','OL'):gate['vs_'+t]=points['scores']['PK-'+t]['mean']>EPS
    return dict(pass_all=all(gate.values()),gate=gate,three=points,clean=robust,
                streams=streams,one=metrics(b),train=metrics(a))
if __name__=='__main__':
    root=Path(__file__).resolve().parent/'recorded'
    result=compare(json.loads((root/'summary.json').read_text()))
    (root/'comparison.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['pass_all'],result['gate'])
