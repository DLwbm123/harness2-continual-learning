"""Descriptive training diagnostics. No observation text, room or object names in the output."""
from collections import Counter
from pathlib import Path
import json

def read(p):return json.loads(p.read_text())

def inspect(ep,same,all_destinations):
    target=ep['goal'].strip(' .!').split()
    word,place=target[2],target[-1]
    known=place in all_destinations
    held=None
    started=0
    action=''
    for step in ep['steps']:
        if not step['valid']:return dict(kind='censored',taken=started,first=action)
        cmd=step['act'].split()
        if held and not action:
            action=cmd[0]
        if cmd[0]=='take':
            held=tuple(cmd[1:3]) if cmd[1]==word else None
            source=tuple(cmd[-2:])
            if held:started=1
        if cmd[0] in ('put','move') and held:
            assert tuple(cmd[1:3])==held
            loc=tuple(cmd[-2:])
            category=loc[0]
            kind=('right' if category==place else
                  'source' if loc==source else
                  'local' if category in same else
                  'other' if category in all_destinations else 'different')
            return dict(kind=kind,taken=started,first=action,
                        returned=loc==source,local=category in same,known=known)
    return dict(kind='capped',taken=started,first=action)

def cohort(root,names,include_covered=False,online=False):
    cases=read(root/'cases.json')
    seen={v['q'] for v in cases}
    ids=read(root/'train.json')
    rooms=[k.split('/')[0].rsplit('-',1)[-1] for k in ids]
    dests={v['dst'] for v in cases}
    labels={v['q']:v['dst'] for v in cases}
    def counter(rows):
        raw=Counter(x['kind'] for x in rows)
        wrong=[x for x in rows if x['kind'] in ('source','local','other','different')]
        return dict(n=len(rows),taken=sum(x['taken'] for x in rows),wrong=len(wrong),
                    wrong_local=sum(x['local'] for x in wrong),wrong_put_first=sum(x['first'] in ('move','put') for x in wrong),
                    **{k:raw[k] for k in ['censored','capped','right','source','local','other','different']})
    result={}
    for name in names:
        if online:
            src=root.parent/('trial347' if name=='I' else 'trial344')
            assert (src/'sealed').is_file() and (src/'output'/('entry'+name+'4')/'stats.json').is_file()
            seq=[r for j in range(1,5)for r in read(src/'output'/('group'+name+str(j)+'.json'))]
            assert len(seq)==144
        else:
            seq=read(root/'output'/('test'+name+'.json'))
            assert len(seq)==72
        by={}
        for ep in seq:
            q=ep['q']
            if not include_covered and q in seen:continue
            options={v for t,v in labels.items() if rooms[t]==rooms[q]}
            by.setdefault(q,[]).append(inspect(ep,options,dests))
        result[name]=dict(items={str(k):counter(v) for k,v in sorted(by.items())},
                          total=counter([v for values in by.values() for v in values]))
        assert len(by)==(9 if include_covered else 4)
    return result

def check(root):
    assert (root/'guard.exit').read_text().strip()=='0'
    result=dict(previous=cohort(root.parent/'trial346',('n4','I')))
    result['online']=cohort(root.parent/'trial346',('R','C','I'),online=True)
    report=read(root/'output/report.json')
    if report['stage']=='completed':
        result['current']=cohort(root,('n4','I','J','G'))
        req=read(root/'requests.json')
        active=report['selection']['items']
        observed={req[v['b']]['dst'] for v in active}
        base={v['q'] for v in read(root/'cases.json')}
        data=read(root/'output/testn4.json')
        goals={ep['q']:ep['goal'].strip(' .!').split()[-1] for ep in data}
        result['coverage']={}
        for q in sorted(set(goals)-base):
            result['coverage'][str(q)]=dict(direct=goals[q] in {goals[k] for k in base},
                alternate=goals[q] in observed,
                pairs=sum(req[x['b']]['dst']==goals[q] for x in active))
    return result
if __name__=='__main__':print(json.dumps(check(Path('.').resolve())))