"""Paired progress on legal actions, scored without the environment's outcome."""
from collections import Counter
import re

def level(goal,steps):
    words=set(re.findall(r'[a-z0-9]+',goal.lower()))
    assert 'two' in words
    # Both public dual-object forms end with the requested receptacle.
    dest=re.findall(r'[a-z0-9]+',goal.lower())[-1]
    obj=re.search(r'\btwo\s+([a-z0-9]+)',goal.lower())[1]
    taken=set()
    placed=set()
    held=None
    for step in steps:
        a=step['act']
        assert step['valid'] and a in step['menu']
        parts=a.split()
        if len(parts)<3:continue
        key=tuple(parts[1:3])
        if parts[0]=='take':
            held=key
            if key[0]==obj:
                taken.add(key)
                placed.discard(key)
        if parts[0] in ('move','put'):
            if key==held and key[0]==obj and parts[-2]==dest:
                placed.add(key)
            held=None
    return (min(2,len(taken)),min(2,len(placed)))

def stage(goal,steps):
    n,m=level(goal,steps)
    return 2 if m else int(n>0)

def summarize(pairs,room):
    by=Counter();before=Counter()
    wins=[]
    for d in pairs:
        diff=[i-j for i,j in d['ends']]
        assert len(diff)==2
        v='teacher' if min(diff)>0 else 'student' if max(diff)<0 else 'abstain'
        d['choice']=v
        by[v]+=1
        if v=='abstain':continue
        a,b=d['immediate']
        before['already' if (a>b if v=='teacher' else a<b) else 'delayed']+=1
        wins.append(d)
    rooms={room[x['q']] for x in wins}
    counts=Counter(x['q'] for x in wins)
    advance=(len(wins)>=4 and len(rooms)>=3 and min(by['teacher'],by['student'])>0)
    return dict(count=len(pairs),decisions=dict(by),when=dict(before),parents=len(counts),
                layouts=len(rooms),accepted=len(wins),advance=advance),counts

def compare(dev):
    assert set(dev)=={'N','T','P'}
    agg={}
    for k,x in dev.items():
        assert len(x)==18 and [(d['q'],d['rep']) for d in x]==[(q,r) for q in range(9) for r in range(2)]
        full=[int(v['level'][1]==2) for v in x]
        agg[k]=dict(full=sum(full),first=sum(v['level'][1]>0 for v in x),
                    zero=sum(not sum(v['level']) for v in x),invalid=sum(v['invalid'] for v in x),
                    parents=[sum(full[i:i+2]) for i in range(0,len(full),2)])
    a=agg['P']
    for k in ('N','T'):
        b=agg[k]
        deltas=[u-v for u,v in zip(a['parents'],b['parents'],strict=True)]
        b['net']=sum((v>0)-(v<0) for v in deltas)
    return dict(arms=agg,advance=all(a['full']-agg[k]['full']>=2 and agg[k]['net']>=2 and
                                   a['first']>=agg[k]['first'] for k in ('N','T')))
