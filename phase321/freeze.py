"""Select using sealed first passes only. Never consult a replication before enrollment."""
from collections import defaultdict,Counter
from pathlib import Path
import json,random
from selector import paired
from select_action import nominate

def read(p):return json.loads(p.read_text())

def previous_pairs(previous):
    old={}
    for j in range(2,6):
        def f(z,t):return read(previous/f's{j}.{z}.{t}')
        a=f(0,'prior')
        assert a==f(1,'prior')
        for t in range(0,len(a),8):
            arms=[f(z,f'{t}.part')['rows'] for z in (0,1)]
            for d,left,right in zip(a[t:t+8],*arms,strict=True):
                q=paired(d,left,right)
                assert q['stage']==j and q['scene']//2==j
                old[j,q['index']]=(q,left['arm'])
    assert len(old)==229
    return old

def prepare(tokenizer):
    fixed=Path('first')
    menus=Path('menus')
    assert read(fixed/'guard.exit')==read(menus/'guard.exit')==0
    prev=previous_pairs(fixed/'output')
    settings=read(menus/'output/fixed.json')
    assert settings['arms']=='UVKS' and settings['n']==310
    public=[e for i in settings['starts'] for e in read(menus/'output'/f'part{i}.json')['records']]
    groups=defaultdict(list)
    idx=Counter()
    sizes=Counter()
    candidates=Counter()
    cases=nominate(tokenizer)
    assert len(cases)==310
    for i,(c,obs) in enumerate(zip(cases,public,strict=True)):
        assert all(c[k]==obs[k] for k in ('stage','scene','turn'))
        uniq=list(dict.fromkeys(c['commands']))
        assert [uniq.index(y) for y in c['commands']]==obs['groups']
        j,s=c['stage'],c['scene']
        if j<2 or c['commands'][0]==c['commands'][2]:continue
        h=idx[j]
        q,first_arm=prev[j,h]
        idx[j]+=1
        sizes[s]+=1
        assert q['turn']==c['turn'] and q['scene']==s
        if q['cut']:continue
        pos=int(q['k']-q['u']>1.e-10)
        candidates[s]+=pos
        g=2*obs['opportunity'][0]+obs['opportunity'][2]
        groups[s,g].append(dict(case=i,stage=j,scene=s,g=g,pos=pos,arm=1-first_arm,
                                old=q['k']-q['u']))
    assert sum(sizes.values())==len(prev)
    assert [sizes[k] for k in range(4,12)]==[42,17,38,43,27,10,17,35]
    strata=[]
    enrolled=[]
    for (s,g),rows in sorted(groups.items()):
        positive=[x for x in rows if x['pos']]
        rest=[x for x in rows if not x['pos']]
        p,c=len(positive),len(rest)
        m=min(c,max(2,p)) if candidates[s] else 0
        sample=random.Random(3210000+s*10+g).sample(rest,m)
        enrolled.extend(positive+sample)
        strata.append(dict(scene=s,g=g,p=p,c=c,m=m))
    enrolled.sort(key=lambda v:v['case'])
    assert sum(x['pos'] for x in enrolled)==sum(candidates.values())
    assert len(enrolled)==len(set(t['case'] for t in enrolled))
    return dict(sizes=[sizes[k] for k in range(4,12)],strata=strata,plan=enrolled),cases
