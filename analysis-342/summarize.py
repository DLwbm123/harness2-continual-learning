"""Seed-paired summaries. A trial is one complete sequential curriculum."""
import math,json,itertools
from statistics import mean,stdev
from collections import defaultdict
from pathlib import Path

def delta(xs):
    w=sum(v>1e-12 for v in xs)
    l=sum(v< -1e-12 for v in xs)
    m=w+l
    p=min(1.,2*sum(math.comb(m,k) for k in range(min(w,l)+1))/(2**m))
    return dict(delta=mean(xs),se=stdev(xs)/math.sqrt(len(xs)),w=w,l=l,tie=len(xs)-m,p_sign=p)

def collect(folder,extended):
    return stats((json.loads(p.read_text()) for p in folder.glob('*.json')),extended)

def stats(rows,extended):
    groups=defaultdict(dict)
    for z in rows:
        arm,s,n,sp,lr,beta=z['job']
        assert (lr,beta)==(.003,.3)
        key=(arm,sp,n)
        assert s not in groups[key]
        x=z['metrics']
        assert 0<=x['final']<=1 and 0<=x['learned']<=1
        assert abs(x['learned']-x['final']-7*x['forget']/8)<1e-10
        assert all(math.isfinite(v) for a in x.values() for v in (a if isinstance(a,list) else [a]))
        groups[key][s]=x
    result={}
    for n,sp in [(300,True),(300,False)]+([(900,True)] if extended else []):
        label=('sparse' if sp else 'progress')+str(n)
        arms=sorted(a for a,r,u in groups if r==sp and u==n)
        seeds=list(range(400,408 if n==900 else 420)) if extended else list(range(200,220))
        m={};cmp={}
        for a in arms:
            d=groups[a,sp,n]
            assert sorted(d)==seeds
            keys=[k for k,v in d[seeds[0]].items() if not isinstance(v,list)]
            m[a]={k:mean(d[i][k] for i in seeds) for k in keys}
            m[a]['se']=stdev(d[i]['final'] for i in seeds)/math.sqrt(len(seeds))
        def series(a,k='final'):return [groups[a,sp,n][i][k] for i in seeds]
        for arm in arms:
            if arm!='full':
                cmp[arm]=delta([y-x for y,x in zip(series('full'),series(arm))])
        out=dict(metrics=m,vs=cmp,seeds=seeds)
        if extended and n==300:
            names=['full','last_off','last_snap','last_both']
            for i in seeds:
                fs=[groups[a,sp,n][i] for a in names]
                assert all(row['stage_mean'][:-1]==fs[0]['stage_mean'][:-1] and
                           row['pre_last']==fs[0]['pre_last'] and row['old_before']==fs[0]['old_before'] for row in fs)
            out['within']={}
            for k in ('post_last','old_after','final','n_last','last_old_calls'):
                f,x,h,y=[series(a,k) for a in names]
                out['within'][k]=dict(live=delta([a-b for a,b in zip(f,x)]),
                        fixed=delta([a-b for a,b in zip(h,y)]),
                        interaction=delta([a-b-c+d for a,b,c,d in zip(f,x,h,y)]))
        result[label]=out
    return result

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    for k in ('samples','ablation'):
        print(json.dumps(collect(root/k,k=='ablation'),indent=2))
