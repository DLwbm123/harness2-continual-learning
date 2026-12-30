"""Compare a cross-fitted router to fixed choices. The report is recomputable offline."""
from pathlib import Path
from fractions import Fraction
from statistics import mean
from collections import Counter,defaultdict
import json

def progress(steps,word,dst):
    # The final action can have no observation because the simulator masks terminal feedback.
    # Count legal changes of custody. The same item cannot be in two places.
    held=None
    taken=set()
    placed={}
    placed_now=False
    for x in steps:
        assert x['valid'] and x['act'] in x['menu']
        a=x['act'].split()
        placed_now=False
        if a[0]=='take':
            held=tuple(a[1:3])
            placed.pop(held,None)
            if a[1]==word:taken.add(held)
        elif a[0] in ('move','put'):
            obj=tuple(a[1:3])
            if held==obj and a[1]==word and a[-2]==dst:
                placed[obj]=tuple(a[-2:])
                placed_now=True
            held=None
    together=max(Counter(placed.values()).values(),default=0)
    return dict(value=(min(2,len(taken))+min(2,together))/4,placed_now=placed_now,strict=int(together>=2))

def single(s,r):
    assert s['key']==r['key']
    t=r['steps']
    c=r['cut']
    f=lambda n:progress(s['prefix']+t[:n],s['word'],s['dst'])
    assert 0<=c<=min(len(t),4) and len(t)<=12
    assert not any(f(j)['placed_now'] for j in range(1,c))
    assert c==4 or c==len(t) or f(c)['placed_now']
    b=f(0)['value'];p=f(c)['value'];y=f(len(t))
    assert r['calls']>=len(t)+2*int(r['invalid']) and r['calls']<=24
    return dict(key=r['key'],arm=r['arm'],r=r['rep'],start=b,at_cut=p,v=y['value'],u=y['value']-b,
                suffix=y['value']-p,strict=y['strict'],invalid=int(r['invalid']),length=len(t),cut=c,
                calls=r['calls'],tokens=r['tokens'])

def group_mean(pairs):
    d=defaultdict(list)
    for k,v in pairs:d[k].append(v)
    return {k:mean(v) for k,v in d.items()}

def compute(panel,rows):
    ids=[v['key'] for v in panel]
    assert ids==list(range(len(ids))) and len({(v['q'],v['kind']) for v in panel})==len(panel)
    assert {s['q'] for s in panel if s['kind']=='S'}==set(range(9))
    assert len({s['layout'] for s in panel})==4
    assert all(len({s['layout'] for s in panel if s['q']==q})==1 for q in range(9))
    candidates='NOBT'
    table={(r['key'],r['arm'],r['r']):r for r in rows}
    assert len(table)==len(rows)==len(ids)*16
    for i in ids:
        recs=[table[i,a,j] for a in candidates for j in range(4)]
        assert len({r['start'] for r in recs})==1
        assert all(r['u']==r['v']-r['start'] and r['suffix']==r['v']-r['at_cut'] for r in recs)
    def choose(key,choices,reps,same=False):
        me=panel[key]
        other=[i for i in ids if panel[i]['kind']==me['kind'] and panel[i]['layout']!=me['layout']]
        pool=[key] if same else other
        def value(arm):
            # There is at most one state per parent in this category.
            v=group_mean((panel[i]['layout'],Fraction(table[i,arm,r]['u'])) for i in pool for r in reps)
            return mean(v.values()) if v else Fraction(0)
        return max(choices,key=value)
    rules={a:[a]*len(ids) for a in candidates}
    rules.update(route=[choose(i,'NOB',[0,1]) for i in ids],
                 template=[choose(i,'NTB',[0,1]) for i in ids],
                 local=[choose(i,'NOB',[0,1],True) for i in ids],
                 optimistic=[choose(i,'NOB',[2,3],True) for i in ids])
    def evaluate(rule):
        rr=[(panel[i],table[i,rule[i],r]) for i in ids for r in (2,3)]
        def parents(k='u',entries=rr):
            return group_mean((s['q'],a[k]) for s,a in entries)
        def layouts():
            return group_mean((group,mean(parents(entries=[(s,a) for s,a in rr if s['layout']==group]).values()))
                              for group in sorted({s['layout'] for s,_ in rr}))
        l=layouts()
        return dict(by_parent={str(k):v for k,v in parents().items()},
                    by_layout={str(k):v for k,v in l.items()},layout_mean=mean(l.values()),
                    by_rep=[mean(parents(entries=[(s,a) for s,a in rr if a['r']==j]).values()) for j in (2,3)],
                    choice=dict(Counter(rule)),
                    by_kind=group_mean((s['kind'],a['u']) for s,a in rr),
                    counts={k:sum(a[k] for s,a in rr) for k in ('strict','invalid','calls','tokens','length')},
                    **{k:mean(parents(k).values()) for k in ('u','strict','invalid','suffix','v','start','length')})
    result={k:evaluate(x) for k,x in rules.items()}
    # Tiny arithmetic ties use the fixed candidate order. No evaluation outcomes enter the routing rule.
    best=max(candidates,key=lambda a:round(result[a]['u'],12))
    route=result['route'];fixed=result[best];plain=result['N']
    def contrast(a,b):
        x,y=result[a],result[b]
        out=dict(delta=x['u']-y['u'])
        for k in ('by_parent','by_layout'):
            z=[x[k][i]-y[k][i] for i in x[k]]
            out[k]=[sum(v>1e-12 for v in z),sum(abs(v)<=1e-12 for v in z),sum(v< -1e-12 for v in z)]
        return out
    diffs={a+'_'+b:contrast(a,b) for a,b in [('route',best),('route','N'),('route','template'),
            ('O','T'),('O','N'),('T','B'),('B','N'),('local',best),('optimistic',best)]}
    enough=route['u']>fixed['u']+1e-12 and all(x>y+1e-12 for x,y in zip(route['by_rep'],plain['by_rep']))
    passed=enough and diffs['route_'+best]['by_layout'][0]>=2
    gate=dict(best=best,route=passed,extra=passed and route['u']>result['template']['u']+1e-12)
    # Exact random-choice controls conditional on the measured set of outcomes.
    mass={a:mean(group_mean((panel[i]['q'],int(choice==a)) for i,choice in enumerate(rules['route'])).values())
          for a in 'NOB'}
    assert abs(sum(mass.values())-1)<1e-9
    random_choice=dict(mass=mass,uniform=mean(result[a]['u'] for a in 'NOB'),
                       matched=sum(result[a]['u']*mass[a] for a in 'NOB'))
    return dict(rules=rules,result=result,gate=gate,diffs=diffs,random_choice=random_choice)

def summarize():
    from panel import batches
    from io328 import out,read
    assert Path('sealed').is_file()
    states=read('panel.json')
    panel=[dict(key=s['key'],kind=s['kind'],layout=s['layout'],q=s['q'],source=s['source'],prefix=len(s['prefix']))
           for s in states]
    rows=[single(states[r['key']],r) for i,_ in enumerate(batches(states)) for arm in 'NOBT'
          for r in read(out(arm+str(i)))]
    assert len(rows)==read('sealed')['count']
    return dict(panel=panel,rows=rows,**compute(panel,rows))

if __name__=='__main__':
    z=json.loads((Path(__file__).resolve().parent/'recorded/summary.json').read_text())
    v=compute(z['panel'],z['rows'])
    assert all(z[k]==w for k,w in v.items())
    print(json.dumps(dict(gate=z['gate'],diffs=z['diffs']),indent=2))
