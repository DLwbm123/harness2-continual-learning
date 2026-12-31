"""Find old training decisions that follow one visible milestone and precede the next."""
from collections import Counter
import re

def progress(goal,actions):
    from core import credit
    s=dict(words=set(re.findall(r'[a-z0-9]+',goal.lower())),held=None,placed=set(),taken=set(),
           value=0.,changed=set(),evidence=[])
    for cmd in actions:credit(s,cmd)
    return s['value']

def clean(z):
    return {k:z[k]for k in ('act','menu','valid','after','obs')}

def harvest():
    from io328 import read,out,Path
    previous=Path('../trial349')
    ids=read('cohort.json')
    origins=[(f,read(Path('../trial328')/out('x'+str(f)))) for f in range(4)]
    origins.append((None,read(previous/out('oldn4'))))
    found={}
    for family,items in origins:
        for ep in items:
            f=ep['f'];q=ep['q']
            assert f in range(4) and family in (None,f)
            if ep['unaligned']:continue
            stages=0;offset=0
            for i,z in enumerate(ep['steps']):
                if not z['valid']:break
                if z['gain']<=0:continue
                stages+=1
                j=offset;offset=i+1
                if stages<=1 or i+1-j>6:continue
                before=[clean(v)for v in ep['steps'][:j]]
                route=[clean(v)for v in ep['steps'][j:i+1]]
                history=tuple(u['act'] for u in before)
                node=f,q,history
                v0=progress(ep['goal'],history)
                v1=progress(ep['goal'],history+tuple(u['act'] for u in route))
                assert before and before[-1]['after']==route[0]['menu'] and 0<v0<v1
                assert len(before)+len(route)<=16 and all(u['act']in u['menu'] for u in route)
                if node in found and len(found[node]['route'])<=len(route):continue
                found[node]=dict(f=f,q=q,id=ids[f][q],goal=ep['goal'],prefix=before,route=route,
                             old=route[0]['act'],v0=v0,v1=v1,stage=stages,source=int(family is None))
    return [dict(idx=i,**z) for i,z in enumerate(found.values())]

def panel(cases):
    return dict(n=len(cases),families=[sum(v['f']==f for v in cases)for f in range(4)],
                parents=len({(v['f'],v['q'])for v in cases}))

def screen(cases,comparison,targets):
    ids={x['idx'] for x in targets if len(x['notes'])==2}
    votes={k:[]for k in ids}
    for v in comparison:
        if v['idx']in ids:
            assert v['rep'] in (0,1)
            votes[v['idx']].append(v['forced']-v['plain'])
    assert all(len(t)==2 for t in votes.values())
    positive=sorted(i for i,t in votes.items()if sum(t)>0)
    selected=panel([cases[i] for i in positive])
    available=panel([cases[i] for i in sorted(ids)])
    return dict(all=panel(cases),available=available,selected=selected,
                eligible=sorted(ids),use=positive,ready=selected['n']>=4 and selected['parents']>=2)

def comparison_summary(rows,info):
    groups={'all':info['eligible'],'selected':info['use'],'others':sorted(set(info['eligible'])-set(info['use']))}
    def stats(data):
        ds=[x['forced']-x['plain']for x in data]
        return dict(n=len(ds),wins=ds.count(1),ties=ds.count(0),losses=ds.count(-1),
                   net=sum(ds),plain=sum(x['plain']for x in data),forced=sum(x['forced']for x in data),
                   disagree=sum(x['different']for x in data))
    return {k:{m:stats([r for r in rows if r['idx'] in ids and r['rep'] in turns])
                for m,turns in [('discovery',(0,1)),('confirmation',(2,3))]}for k,ids in groups.items()}
