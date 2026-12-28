"""Restricted A-only thought experiment on the recorded first-pilot action set.
Run in the original phase 322 runtime with roles.py on PYTHONPATH, replacing neither pilot.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json
from common import load,OUT
from tokenizers import Tokenizer
from verify import get
from decide import Table,nominate
from roles import at,goal_role,matches,catalog
from select_action import apply

def audit():
    split=load(Path('sets.json'))
    t=Table()
    tok=Tokenizer.from_file('model/tokenizer.json')
    bank=set()
    history=defaultdict(lambda: defaultdict(list))
    byrole=defaultdict(Counter)
    byscene=defaultdict(Counter)
    for j in range(6):
        groups=[get('A',j,h) for h in (0,1)]
        data=[]
        pending=[]
        if j:
            data=[r for r in load(OUT/f'{j}.0.coded') if r['role']=='A']
            cases=[c for h in (0,1) for c in nominate(t,groups[h],split['A'][j][h*2:h*2+2],tok,'A',j,h)]
            for c,r in zip(cases,data,strict=True):
                assert c['rec']=={k:v for k,v in r.items() if k!='o'}
                s=c['state']
                role=goal_role(s)
                o,p=r['o'],r['policy']
                u,e,f=[p[x] for x in 'UES']
                a=c['commands']
                def info(store,x):
                    loc=at(a[x])
                    if loc is None:return False
                    if role=='place' and any(v in ('put','move') for _,v,_ in store):
                        return apply(s,'move '+s['held']+' to '+loc+' 1')['value']>s['value']
                    if role=='seek' and a[x] in c['history']:return False
                    return matches(store,s,a[x])
                def choose(store):
                    for x in (u,f,e):
                        if info(store,x):return x
                    return f
                k=choose(bank)
                b=choose(first)
                key=(role,info(bank,k),at(a[u]) in s['words'],a[u] in c['history'])
                hist=history[key]
                val=sum(sum(v)/len(v) for v in hist.values())
                use=k if val>=0 else u
                if u!=k:pending.append((key,r['scene'],o[k]-o[u]))
                for cnt in [byrole[role],byscene[r['scene']]]:
                    cnt.update(n=1,actor=o[u],F=o[f],S=o[b],K=o[k],P=o[use],refused=int(k!=use),
                             num=int(k!=b),increased=int(o[k]>o[b]),decreased=int(o[k]<o[b]))
        for key,i,v in pending:history[key][i].append(v)
        t.commit(j,groups,data,tok)
        for rows in groups:bank.update(catalog(rows,tok))
        if not j:first=bank.copy()
    return dict(byrole=byrole,by_training_scene=byscene,
                mean_vs_anchor={name:sum((v[name]-v['F'])/v['n'] for v in byscene.values())/len(byscene)
                                for name in ['actor','S','K','P']})
if __name__=='__main__':print(json.dumps(audit(),sort_keys=True))
