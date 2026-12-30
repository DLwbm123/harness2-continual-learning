"""Predict whether the current focus should survive the last transition."""
from io328 import *
from collections import Counter

def features(z):
    return json.dumps([z['act'].split()[0],z['obs'].lower().split()[:2],
                       bool(set(z['after'] or [])-set(z['menu']))],separators=(',',':'))

def fit(rows):
    seen=Counter(x[1] for x in rows)
    active=Counter(x[1] for x in rows if x[2])
    return dict(stay={k:(active[k]+1)/(n+2)>.5 for k,n in seen.items()},
                maximum=max(x[3] for x in rows))

def prepare():
    from panel import training
    from prepare import layout
    cases={x['idx']:x for x in training()}
    db={}
    for x in read('../trial332/output/fitG.json'):
        if not x['ok'] or x['idx'] not in cases:continue
        c=cases[x['idx']]
        steps=x['steps']
        for i,z in enumerate(steps):
            key=(c['q'],tuple(y['act'] for y in c['prefix']+steps[:i+1]))
            row=(layout('train',x['q']),features(z),int(i<len(steps)-1),i+1)
            if key in db:assert db[key]==row
            db[key]=row
    rows=list(db.values())
    loo=[]
    for r in sorted(set(v[0] for v in rows)):
        model=fit([v for v in rows if v[0]!=r])
        pred=[(v[2],int(model['stay'].get(v[1],False))) for v in rows if v[0]==r]
        loo.append(dict(n=len(pred),stay=sum(a for a,b in pred),correct=sum(a==b for a,b in pred),
                        false_stop=sum(a>b for a,b in pred),false_continue=sum(a<b for a,b in pred)))
    params=fit(rows)
    save('timer.json',params)
    return dict(rows=len(rows),stay=sum(v[2] for v in rows),maximum=params['maximum'],
                patterns=len(params['stay']),heldout=loo)

def advance(s,draft,policy):
    if 'prior' not in s:s.update(prior='',age=0,kept=0,prevented=0,overruled=0)
    if s['prior'] and s['age']<policy['maximum'] and policy['stay'].get(features(s['steps'][-1]),False):
        s['age']+=1
        s['kept']+=1
        s['prevented']+=int(not draft)
        s['overruled']+=int(bool(draft) and draft!=s['prior'])
        return s['prior']
    s.update(prior=draft,age=int(bool(draft)))
    return draft
