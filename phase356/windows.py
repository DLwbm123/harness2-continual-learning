"""Collect fresh progress states and a separate stratum of earlier unparsed actions."""
from collections import Counter,defaultdict
from random import Random
from records import histrow,credit

def select(episodes):
    assert len(episodes)==144
    hit=defaultdict(dict);count=Counter()
    for ep in episodes:
        assert ep['f']==4 and not ep['trigger'] and not any(x['m']for x in ep['rows'])
        hist=[];prev=0;seen=set()
        for j,s in enumerate(ep['steps']):
            if j>12:break
            v=credit(ep['goal'],hist)
            first=prev<v and v not in seen
            if v in (1,3)and (first or not s['valid']):
                if first:seen.add(v)
                prefix=[histrow(y)for y in ep['steps'][:j]]
                supply=hit[ep['q'],v if first else 0]
                x=dict(source=v if first else 0,goal=ep['goal'],q=ep['q'],prefix=prefix,stage=v,menu=s['menu'])
                state=supply.setdefault(tuple(hist),dict(x=x,n=0,fallback=0))
                assert state['x']==x and j>0
                state['n']+=1
                state['fallback']+=int(not s['valid'])
                count['visits']+=1;count['invalid']+=int(not s['valid'])
            if not s['valid']:break
            hist.append(s['act']);prev=v
    rng=Random(35611);states=[]
    for (q,v),bank in sorted(hit.items()):
        count['available']+=len(bank)
        fail=[k for k in sorted(bank)if bank[k]['fallback']]
        others=[k for k in sorted(bank)if not bank[k]['fallback']]
        rng.shuffle(others)
        for key in fail+others[:(2 if v==1 else 1)]:
            z=bank[key]
            states.append(dict(idx=len(states),n=z['n'],fallback=z['fallback'],**z['x']))
    return states,dict(count)

def short(form,goal):
    w=goal.rstrip(' .!').split()
    assert w.count('two')==1
    return form.format(w[w.index('two')+1],w[-1])

def panel(states):
    return [dict(idx=z['idx'],q=z['q'],stage=z['stage'],kind=z['source'],visits=z['n'],invalid=z['fallback'],
                 start=len(z['prefix']))for z in states]
