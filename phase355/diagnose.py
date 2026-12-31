"""Unprompted policy changes in new rollouts and proposal coverage at first visits."""
from collections import Counter,defaultdict
import json
from pathlib import Path

def matched(z):
    proof=z['proof'];chosen=set(proof['choice']['use']);gain=proof['check']
    meta=z['calibration']['meta']
    def block(rows):
        acc=defaultdict(list)
        for row in rows:
            j=row['idx'];r=row['rep']
            if j not in chosen:continue
            acc[meta[j]['q']].append((j,r,row['pick']))
        return {q:sorted(v)for q,v in acc.items()}
    def step(a,b):
        assert a[:2]==b[:2]
        return int(a[2]==0)-int(b[2]==0)
    base=block(z['free']['G4']['data'])
    result={}
    for k,rr in z['free'].items():
        obs=block(rr['data']);assert set(obs)==set(base)
        shifts=Counter();per={}
        for q in sorted(obs):
            changes=Counter()
            for x,y in zip(obs[q],base[q],strict=True):
                v=step(x,y)
                changes.update(dict(cases=1,new=int(v>0),lost=int(v<0),net=v,proxy=v*gain[x[0]]))
            per[str(q)]=dict(changes);shifts.update(changes)
        result[k]=dict(shift=dict(shifts),per=per)
    return result

def reach():
    from io328 import read,out
    from chain import row
    from measure import ARMS
    from records import credit
    assert Path('guard.exit').read_text().strip()=='0'
    z=read(out('report'))
    if not z['proof']['choice']['ready']:return {}
    examples=read('examples.json');keep=set(z['proof']['choice']['use'])
    support={};byq={};loose=defaultdict(set)
    for i in sorted(keep):
        x=examples[i]
        key=(x['q'],tuple(t['act']for t in x['prefix']))
        cmd=x['choices'][0]
        if key in support:assert cmd==support[key]
        support[key]=cmd;byq[key]=x['stage']
        loose[x['q'],x['stage']].add(cmd)
    allprefix={(x['q'],tuple(t['act']for t in x['prefix']))for x in examples}
    origin=Counter()
    resets=read(out('train1'))+read(out('train2'))
    assert len(resets)==144
    for ep in resets:
        prefix=[]
        for s in ep['steps']:
            if not s['valid']:
                key=ep['q'],tuple(prefix)
                v=credit(ep['goal'],prefix)
                dst=ep['goal'].rstrip(' .!').split()[-1]
                here=any(a.split()[0]in('move','put')and a.split()[-2]==dst for a in s['menu'])
                miss=int(v in (1,3)and not here)
                origin.update(dict(first=1,not_ready=miss,strict=int(row(ep)['strict']),
                      covered=int(key in allprefix),selected=int(key in support),
                      immediately=int(bool(prefix)and prefix[-1].startswith('take '))))
                break
            prefix.append(s['act'])
    counts={};runs={};detail={}
    for name in ARMS:
        rr=read(out('new'+name))
        runs[name]={(x['q'],x['rep']):x for x in rr}
        acc=Counter();seen=set();d=defaultdict(Counter)
        for ep in rr:
            prefix=[];prev=0;passed=set();touched=False
            for s in ep['steps']:
                q=ep['q'];key=(q,tuple(prefix));v=credit(ep['goal'],prefix)
                if key in support:
                    assert byq[key]==v and support[key]in s['menu'] and v not in passed and v>prev
                    seen.add(key);touched=True
                    acc.update(dict(visits=1,proposed=int(s['valid']and s['act']==support[key]),invalid=int(not s['valid'])))
                if prev<v and v in (1,2,3)and v not in passed:
                    passed.add(v)
                    options=set(s['menu'])&loose[q,v]
                    hit=int(s['valid']and s['act']in options)
                    d[str(v)].update(dict(visits=1,available=int(bool(options)),hit=hit))
                    if options:acc.update(dict(applicable=1,match=hit))
                if not s['valid']:break
                prefix.append(s['act']);prev=v
            acc.update(dict(touched=int(touched)))
        counts[name]=dict(aggr=dict(acc),stages=dict(d),unique=len(seen))
    for name in ARMS[1:]:
        changes=defaultdict(Counter)
        for (q,r),ep in runs['G4'].items():
            other=runs[name][q,r];prefix=[];cat='same'
            for a,b in zip(ep['steps'],other['steps']):
                if not a['valid']or not b['valid']:
                    cat='censored';break
                if a['act']!=b['act']:
                    key=(q,tuple(prefix))
                    if key in support:
                        cat='towards'if b['act']==support[key]else 'away'if a['act']==support[key]else 'other'
                    else:
                        cat='outside'
                    break
                prefix.append(a['act'])
            if cat=='same':assert len(ep['steps'])==len(other['steps'])
            dif=row(other)['clean']-row(ep)['clean']
            changes[cat].update(dict(n=1,net=dif))
        assert sum(x['n']for x in changes.values())==72
        assert sum(x['net']for x in changes.values())==z['paired']['E'][name+'_G4']['delta']
        detail[name]=dict(changes)
    return dict(prefixes=len(support),counts=counts,detail=detail,response=matched(z),origin=dict(origin))

if __name__=='__main__':
    d=Path(__file__).resolve().parent/'recorded'
    result=json.loads((d/'summary.json').read_text())
    check=json.loads((d/'attribution.json').read_text())
    if check:
        assert matched(result)==check['response']
        print(check['response']['P']['shift'])
