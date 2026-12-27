"""Freeze all candidates before any new environment call. Only original fit rows are read."""
from copy import deepcopy
from pathlib import Path
import json
import random
from core import credit
from forecast import History,features,labels
from observations import parse

ARMS='UVKS'

def load(p):
    return json.loads(p.read_text())

def initial(words):
    return dict(words=words,value=0.,held=None,taken=set(),changed=set(),placed=set(),evidence=[])

def apply(s,cmd):
    nxt=deepcopy(s)
    credit(nxt,cmd)
    return nxt

def opportunity(s,menu):
    return any(apply(s,c)['value']>s['value'] for c in menu)

def prefer(model,index,menu,words,tried,original):
    scores={}
    for cmd in menu:
        keys=features(cmd,words,tried)
        if cmd==original or model.n[keys[0]]:
            scores[cmd]=model.score(keys)[index]
    best=max(scores.values())
    if scores[original]==best:return original
    return next(cmd for cmd in menu if scores.get(cmd)==best)

def propose(current,static,menu,words,history,original,seed):
    pool=list(sorted(menu))
    random.Random(seed).shuffle(pool)
    tried=set(history)
    return (original,*(prefer(h,n,pool,words,tried,original)
                       for h,n in ((current,1),(current,2),(static,2))))

def family_inputs(j,records,items,tokenizer,current,static):
    trajectories={i:{} for i in range(8)}
    for r in records:
        a=parse(r,tokenizer)
        assert not a['hint']
        a['prompt']=tokenizer.decode(r['ids'][:r['start']],skip_special_tokens=False)
        trajectories[r['i']][r['t']]=a
    visited=set()
    for i,path in trajectories.items():
        history=[]
        menus=[]
        seen=set()
        state=None
        for t in range(13):
            if t not in path:break
            row=path[t]
            if not t:state=initial(row['words'])
            menu=row['menu']
            menus.append(menu)
            seen.update(menu)
            assert row['words']==state['words']
            prefix=(i//4,tuple(history))
            if prefix not in visited and len(menu)>=2 and not opportunity(state,menu):
                seed=3180000+(j*8+i)*16+t
                commands=propose(current,static,menu,state['words'],history,row['act'],seed)
                assert all(c in menu for c in commands)
                if j==1:assert commands[2]==commands[3]
                yield dict(stage=j,scene=2*j+i//4,turn=t,source=items[i//4],history=tuple(history),
                           state=state,menus=tuple(menus),prompt=row['prompt'],
                           seen=frozenset(seen),commands=commands)
            visited.add(prefix)
            before=state['value']
            state=apply(state,row['act'])
            assert abs(state['value']-before-row['gain'])<1.e-8
            history.append(row['act'])

def nominate(tokenizer,source=Path('previous')):
    cohort=load(Path('cohort.json'))
    assert len(cohort)==6 and all(len(m['fit'])==24 for m in cohort)
    current=History()
    cases=[]
    for j in range(6):
        records=load(source/f'5.{j}.rows')
        stats=load(source/f'5.{j}.sample')['stats']
        assert len(records)==stats['eligible'] and stats['unaligned']==0
        if j:
            items=cohort[j]['fit'][:2]
            cases.extend(family_inputs(j,records,items,tokenizer,current,static))
        current.update([(x,y) for scene,prefix,cmd,x,y in labels(records,tokenizer)])
        if j==0:static=deepcopy(current)
    assert 0<len(cases)<=5*8*13
    return cases
