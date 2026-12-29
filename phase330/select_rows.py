"""Offline verified search states. No external memory is supplied to the student."""
from pathlib import Path
from collections import Counter
from options import target
import json

def load(path):return json.loads(Path(path).read_text())

def find(ep, require_match):
    obj=target(ep['goal'])
    op='take '+obj+' '
    steps=ep['steps']
    # The first unambiguous visit and a physically confirmed pickup are both required.
    t=next((i for i,z in enumerate(steps) if any(a.startswith(op) for a in z['menu'])),None)
    if not t:return [],'no_reveal'
    picked=next((i for i,z in enumerate(steps) if i>=t and z['act'].startswith(op) and z['valid']),None)
    if picked is None:return [],'no_pickup'
    w=steps[picked]
    chosen=w['act'].split()
    if not w['obs'].lower().startswith('you pick up the '+' '.join(chosen[1:3])+' from '):
        return [],'no_confirmation'
    if any(not z['valid'] for z in steps[:picked+1]):return [],'fallback'
    place=' '.join(chosen[-2:])
    if w['act'] not in steps[t]['menu']:return [],'different_target'
    step=t-1
    event=steps[step]
    if event['act'] not in ('go to '+place,'open '+place,'examine '+place):
        return [],'not_local'
    if require_match and event.get('recommend')!=event['act']:return [],'unmatched'
    turns=[step]
    if event['act']=='open '+place and step and steps[step-1]['act']=='go to '+place:
        prev=steps[step-1]
        if not require_match or prev.get('recommend')==prev['act']:turns.insert(0,step-1)
    rows=ep['rows']
    if rows and 't' in rows[0]:
        aligned={r['t']:r for r in rows}
    elif len(rows)==sum(z['valid'] for z in steps):
        aligned=dict(zip([i for i,z in enumerate(steps) if z['valid']],rows,strict=True))
    else:return [],'unaligned'
    if any(i not in aligned for i in turns):return [],'unaligned'
    if require_match:assert all(aligned[i]['m'] for i in turns)
    return [dict(p=aligned[i]['p'],y=aligned[i]['y']) for i in turns],'used'

def extract(arm):
    examples={};reasons=Counter()
    for f in range(1,4):
        file=Path('../trial328/output')/f'x{f}.json' if arm=='N' else Path('../trial329/output')/f'{arm}{f}.json'
        eps=load(file)
        assert len(eps)==16
        for e in eps:
            rows,reason=find(e,arm!='N')
            reasons[reason]+=1
            if rows:examples.setdefault((f,e['q']),[]).append(rows)
    data=[]
    for (f,q),groups in sorted(examples.items()):
        for group in groups:
            for row in group:
                data.append(dict(**row,w=1/(len(groups)*len(group)),q=f'{f}.{q}'))
    return data,dict(trials=sum(reasons.values()),used=reasons['used'],reasons=dict(reasons),n=len(data),
                     parents=len(examples),per_family=[sum(k[0]==f for k in examples) for f in range(1,4)])
def anchors():
    out=[]
    for f in range(4):
        eps=load(f'../trial328/output/x{f}.json')
        for q in range(4):
            row=next(r for e in eps if e['q']==q for r in e['rows'])
            out.append(dict(p=row['p'],y=row['y'],q=f'{f}.{q}',w=1))
    return out
