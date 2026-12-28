"""Read-only post hoc diagnostic. Distinguish prefixes, command repetitions, and gradient scale."""
from collections import Counter
from pathlib import Path
from math import sqrt
import json
from common import load,OUT
from rules import ARMS,NAMES,decision

def examples(records,arm):
    sel={}
    for r in records:
        z=decision(arm,r)
        if z['reason']!='taught':continue
        a=z['proposed']
        action=(a,0) if z['d']>0 else (0,a)
        key=r['scene'],r['idx']
        assert key not in sel
        sel[key]=action
    return sel

def distinguish(active,others):
    common=active.keys()&others.keys()
    equal=sum(active[k]==others[k] for k in common)
    return dict(active=len(active),other=len(others),both_positions=len(common),same_pair=equal,
                different_actions=len(common)-equal,active_only=len(active)-len(common),
                other_only=len(others)-len(common))

def digest(arm,j):
    base=OUT/f'{arm}.{j}'
    get=lambda ext:load(Path(str(base)+'.'+ext))
    rows=get('review')['feedback']
    batch=get('pairs')
    report=get('update')
    opt=report.get('aux',{})
    selected=examples(rows,arm)
    assert len(selected)==report['selected']==len(batch)
    assert {(p['scene'],p['idx']) for p in batch}==set(selected)
    prefix_counts=Counter(p['scene'] for p in batch)
    positive=Counter((p['scene'],tuple(p['cmd'][0])) for p in batch)
    negative=Counter((p['scene'],tuple(p['cmd'][1])) for p in batch)
    couples=Counter((p['scene'],tuple(p['cmd'][0]),tuple(p['cmd'][1])) for p in batch)
    support=Counter()
    for r in rows:
        k,s=r['policy']['K'],r['policy']['S']
        if k==s:key='same'
        elif k==0:key='restore'
        elif s==0:key='extra'
        else:key='different'
        support[key]+=1
        if (r['scene'],r['idx']) in selected:support['selected_'+key]+=1
    record=dict(source=NAMES[arm],stage=j,used=report['used'],selected=len(batch),support=support,
                scenes=len(prefix_counts),different_positive=len(positive),different_negative=len(negative),
                different_pair=len(couples),largest_scene=max(prefix_counts.values(),default=0),
                largest_positive=max(positive.values(),default=0),
                on_this_path={NAMES[k]:distinguish(selected,examples(rows,k)) for k in '123'})
    if not report['used']:return record
    r=opt['pair_weighted_norm']/opt['rl_norm']
    total=sqrt(1+r*r+2*r*opt['cosine'])
    assert abs(total*opt['rl_norm']-report['norm'])<1.e-5
    record.update(ratio=r,cos_pair_rl=opt['cosine'],cos_joint_rl=(1+r*opt['cosine'])/total,
                  flip_fraction=opt['sign_flips']/851968,margin=opt['margin_change'],
                  projected_difference=opt['shadow_change']/report['change_norm'])
    return record

if __name__=='__main__':
    records=[digest(a,j) for a in ARMS for j in range(1,6)]
    print(json.dumps(dict(by_stage=records),allow_nan=False,separators=(',',':')))
