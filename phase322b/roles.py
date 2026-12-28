"""Descriptive training-only audit of which next operation is still needed.
Run in the completed first pilot; current B and all later training/evaluation records are excluded.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json
from common import OUT,load
from verify import get
from decide import Table,nominate
from tokenizers import Tokenizer
from observations import parse
from select_action import apply

def goal_role(s):
    if not s['held']:return 'seek'
    if s['words'] & {'hot','clean','cool','heat'} and s['held'] not in s['changed']:return 'process'
    if s['words'] & {'look','examine'}:return 'inspect'
    return 'place'

def at(cmd):
    v=cmd.split()
    return v[2] if v[:2]==['go','to'] else None

def catalog(rows,tok):
    """Observed public menu relationships, without using an environment or inferring a hidden graph."""
    transitions=set()
    for x in rows:
        r=parse(x,tok)
        for a in r['menu']:
            w=a.split()
            if len(w)<5:continue
            if w[0]=='take':
                transitions.add((w[-2],w[0],w[1]))
            elif w[0] in ('move','put','clean','cool','heat'):
                transitions.add((w[-2],w[0],None))
    return transitions

def matches(catalog,s,a):
    place=at(a)
    if not place:return False
    for loc,verb,target in catalog:
        if loc!=place:continue
        if verb=='take':
            if not s['held'] and target in s['words']:return True
            continue
        if not s['held']:continue
        probe=verb+' '+s['held']+(' to ' if verb in ('put','move') else ' with ')+loc+' 1'
        if apply(s,probe)['value']>s['value']:return True
    return False

def audit():
    split=load(Path('sets.json'))
    t=Table()
    tok=Tokenizer.from_file('model/tokenizer.json')
    bank=set()
    table=defaultdict(Counter)
    byrole=defaultdict(Counter)
    activated=defaultdict(Counter)
    distribution=defaultdict(lambda:defaultdict(Counter))
    for j in range(6):
        groups=[get('A',j,h) for h in (0,1)]
        data=[]
        if j:
            data=[r for r in load(OUT/f'{j}.0.coded') if r['role']=='A']
            cases=[c for h in (0,1) for c in nominate(t,groups[h],split['A'][j][h*2:h*2+2],tok,'A',j,h)]
            for c,r in zip(cases,data,strict=True):
                assert c['rec']=={k:v for k,v in r.items() if k!='o'}
                s=c['state']
                role=goal_role(s)
                o,p=r['o'],r['policy']
                byrole[role].update(n=1,any_offer=max(o),best_minus_actor=max(o)-o[0],
                                    **{k:o[p[k]] for k in 'UESK'})
                for a,hit in zip(c['commands'],o,strict=True):
                    loc=at(a)
                    if loc is None:continue
                    fk=matches(first,s,a)
                    ck=matches(bank,s,a)
                    assert not fk or ck
                    support='first' if fk else 'later' if ck else 'none'
                    activated[role+'_'+support].update(n=1,offers=hit)
                    key=role+('_goal' if loc in s['words'] else '_other')
                    table[key].update(n=1,offers=hit)
                    for name in (role+'_'+support,key):
                        distribution[name][r['scene']].update(n=1,offers=hit)
        t.commit(j,groups,data,tok)
        for rows in groups:bank.update(catalog(rows,tok))
        if not j:first=bank.copy()
    spread={}
    for k,m in distribution.items():
        spread[k]=dict(scenes=len(m),families=len({i//4 for i in m}),
                       positive_scenes=sum(v['offers']>0 for v in m.values()),
                       positive_families=len({i//4 for i,v in m.items() if v['offers']}),
                       maximum_in_one=max(v['offers'] for v in m.values()))
    return dict(stages=byrole,navigation=table,prior=activated,spread=spread)

if __name__=='__main__':print(json.dumps(audit(),sort_keys=True))
