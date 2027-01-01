"""Summaries from the student's saved training actions. Nothing below reads evaluation episodes."""
from pathlib import Path
from collections import Counter
import json
from itertools import combinations

COLS = ('q','rep','stage','frontier','first','put','again','both','clean','strict','gap','unaligned','n',
        'opportunities','used','wrong','possible','command','response','start','carried')

def totals(rows):
    c = Counter()
    for x in rows:
        c['episodes'] += 1
        for name in COLS[3:]:
            c[name] += x[name]
        if x['first'] and not x['put']:
            c['missed'] += 1
            c['miss_possible'] += x['possible']
            c['miss_wrong'] += int(x['wrong']>0)
            c['miss_gap'] += x['gap']
    assert c['first'] - c['put'] == c['missed']
    return dict(c)

def pathways(data):
    output={}
    for tag,ns in [('common',[4,7,10]),('last',[10,11,12]),('available',[5,6,8,9])]:
        if not all(str(i) in data for i in ns):continue
        chosen={(n,x[0],x[1]) for n in ns for x in data[str(n)]['P']
                if tag!='available' or x[2]==1}
        output[tag]={}
        for k in ('R','P','B','S'):
            # A different teacher can start after a take here. Exclude B from this comparison.
            if tag=='available' and k=='B':continue
            groups=[dict(zip(COLS,x,strict=True)) for n in ns for x in data[str(n)][k]
                    if (n,x[0],x[1]) in chosen]
            assert len(groups)==len(chosen)
            if tag!='available':assert len(groups)==108 and all(r['stage']==0 for r in groups)
            output[tag][k]=dict(all=totals(groups),outer=totals([r for r in groups if r['q']in(1,2,4,6)]),
                        parents=[totals([r for r in groups if r['q']==i]) for i in range(9)])
    return output

def agreement(groups):
    out={}
    for k,by in groups.items():
        contrast=Counter()
        for block in by:
            for x in block:
                r=x['scores']
                J=x['progress']
                assert x['strict']==J.count(4)
                contrast['groups']+=1
                contrast['variable']+=int(len(set(r))>1)
                for key in ('strict','success'):
                    mixed=0<x[key]<4
                    contrast[key+'_mixed']+=int(mixed)
                    contrast[key+'_flat']+=int(mixed and len(set(r))==1)
                for i,j in combinations(range(4),2):
                    if (J[i]==4)==(J[j]==4):continue
                    a,b=(i,j) if J[i]==4 else (j,i)
                    contrast['higher' if r[a]>r[b] else 'lower' if r[a]<r[b] else 'equal'] += 1
        out[k]=dict(contrast)
    return out

if __name__=='__main__':
    root=Path(__file__).parent/'recorded'
    z=json.loads((root/'summary.json').read_text())
    s=json.loads((root/'training.json').read_text())
    assert agreement(z['groups'])==s['reward']
    for tag,ns in [('common',[4,7,10]),('last',[10,11,12])]:
        for k,a in s['pathways'][tag].items():
            assert sum(x['success']for n in ns for x in z['groups'][k][n-1])==a['all']['clean']
            assert a['all']['episodes']==108 and a['outer']['episodes']==48
    print('Verified training summaries.')
