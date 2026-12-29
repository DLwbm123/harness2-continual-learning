"""Match paths independently of rank or score. No simulator used here."""
from collections import Counter
from io328 import *
from prepare import held,paired,aggregate
import re

def training():
    src=read('../trial332/output/support.json')['sources']
    gains=Counter()
    for g,n in zip(src['G'],src['N'],strict=True):
        assert all(g[k]==n[k] for k in ('q','idx','rep'))
        gains[g['idx']]+=(int(g['ok'])-int(n['ok']))/2
    return [dict(x,adv=gains[x['idx']]) for x in held('train') if not x['rep'] and gains[x['idx']]>0]

def examples(students):
    rows=[]
    norms=Counter()
    gains={x['idx']:x['adv'] for x in training()}
    for x in students:
        if not x['ok'] and x['rows']:norms[x['q']]+=gains[x['idx']]
    for x in students:
        if x['ok']:continue
        q=x['q']
        for r in x['rows']:
            rows.append(dict(r,q=str(q),w=gains[x['idx']]/norms[q]/len(x['rows'])))
    assert abs(sum(x['w'] for x in rows)-len(norms))<1.e-6
    return rows

def review(trials):
    diff={k:paired(trials,k[0],k[1]) for k in ('SN','FN','SF')}
    ok={k:v['net']>=3 and v['parents']>=2 for k,v in diff.items()}
    return dict(diff=diff,counts=aggregate(trials),passed=ok,advance=ok['SN'] or ok['FN'])

def strict(goal,steps):
    a=re.findall(r'[a-z0-9]+',goal.lower())
    assert a[1]=='two'
    placed={}
    current=None
    for s in steps:
        cmd=s['act']
        assert s['valid'] and cmd in s['menu']
        w=cmd.split()
        if w[0]=='take':
            current=tuple(w[1:3])
            placed.pop(current,None)
        elif w[0] in ('move','put'):
            if current==tuple(w[1:3]) and w[1]==a[2] and w[-2]==a[-1]:
                placed[current]=tuple(w[-2:])
            current=None
    return dict(first=int(len(placed)>0),both=int(len(placed)>=2),same=int(any(k>=2 for k in Counter(placed.values()).values())))

def evaluate(runs,gate):
    panel={k:{field:sum(x[field] for x in rows) for field in ('first','both','same','invalid')} for k,rows in runs.items()}
    trials={k:[dict(q=x['q'],rep=x['rep'],idx=x['q'],ok=x['same']) for x in rows] for k,rows in runs.items()}
    diff={k:paired(trials,k[0],k[1]) for k in ('SN','FN','SF')}
    candidates=[arm for arm in 'SF' if gate['passed'][arm+'N'] and diff[arm+'N']['net']>=2
                and diff[arm+'N']['parents']>=2 and panel[arm]['first']>=panel['N']['first']]
    return dict(panel=panel,paired=diff,candidates=candidates)
