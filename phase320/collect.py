"""Validate the local sealed choices. Export scene-level sufficient statistics only."""
from collections import Counter
from pathlib import Path
import json
import math
from selector import fit,predict,paired

OUT=Path('output')
SIZES=[31,14,42,17,38,43,27,10,17,35]
POLICIES='UKJRLF'
def get(p):
    return json.loads(Path(p).read_text())

def cell(rows):
    r=dict(n=len(rows),stage=rows[0]['stage'],cut=sum(d['cut'] for d in rows),
           calls=sum(d['call'] for d in rows),tokens=sum(d['tokens'] for d in rows),
           agree=sum(abs(d['x'][1]) for d in rows))
    r['options']={}
    for code in POLICIES+'O':
        def use(d):
            if code=='O':return int(d['k']>d['u'])
            if code in 'UK':return int(code=='K')
            return d[code]
        scores=[d['k'] if use(d) else d['u'] for d in rows]
        diff=[y-d['u'] for y,d in zip(scores,rows)]
        r['options'][code]=dict(switched=sum(use(d) for d in rows),total=math.fsum(scores),
                any_gain=sum(z>0 for z in scores),plus=sum(z>1.e-10 for z in diff),
                minus=sum(z< -1.e-10 for z in diff),positive=math.fsum(max(x,0) for x in diff),
                negative=math.fsum(min(x,0) for x in diff))
    r['changed']={c:sum(x[c]!=x['R'] for x in rows) for c in 'JLF'}
    r['judge_split']=sum(x['x'][1]==0 for x in rows)
    r['risk_veto']=sum(x['L'] and not x['R'] for x in rows)
    r['votes']=[]
    for z in (-1,0,1):
        sub=[x for x in rows if x['x'][1]==z]
        r['votes'].append([len(sub),math.fsum(x['k']-x['u'] for x in sub),sum(x['R'] for x in sub)])
    return r

def audit_prior(j,prior,history,votes):
    w=fit(history)
    frozen=fit([z for z in history if z['stage']==1])
    for i,x in enumerate(prior):
        assert x['index']==i and x['stage']==j and x['turn'] in range(13)
        assert len(x['x'])==18 and x['x'][0]==1
        p,m=predict(w,x['x'])
        _,o=predict(frozen,x['x'])
        assert abs(x['est']-p)<1.e-8 and abs(x['low']-m)<1.e-8
        assert x['R']==int(m>1.e-10) and x['F']==int(o>1.e-10) and x['L']==int(p>1.e-10)
        v=votes[0][i]+votes[1][i]
        assert x['J']==int(v==2) and x['x'][1]==v-1
    assert [x['scene'] for x in prior]==[s for s in (2*j,2*j+1) for _ in range(SIZES[s-2])]

def gather(stages=5):
    start=int(Path('start').read_text())
    end=int(Path('deadline').read_text())
    events=[json.loads(t) for t in Path('resources.jsonl').read_text().splitlines() if t.endswith('}')]
    assert end-start==21600 and start<=events[0]['at']<=events[-1]['at']<end
    assert max(x['bytes'] for x in events)<5*10**9 and stages in range(1,6)
    cost=dict(disk_bytes=max(x['bytes'] for x in events),seconds=round(events[-1]['at']-start,2))
    if stages==5:
        assert int(Path('guard.exit').read_text())==0 and events[-1]['exit']=={'5':0,'7':0}
        assert all(get(OUT/(k+'.done'))['ok']==1 for k in '57')
        cost['memory_mib']=[get(OUT/(k+'.sample.ok'))['sampled_peak_mib'] for k in '57']
    counts=[]
    history=[]
    steps=0
    for j in range(1,stages+1):
        base=OUT/f's{j}'
        def read(z,label):return get(base.with_suffix(f'.{z}.{label}'))
        prior=read(0,'prior')
        assert prior==read(1,'prior')
        audit_prior(j,prior,history,[read(z,'vote') for z in [0,1]])
        arms=[]
        for side in (0,1):
            done=read(side,'complete')
            pieces=[read(side,f'{t}.part') for t in range(0,len(prior),8)]
            branch=[r for piece in pieces for r in piece['rows']]
            assert sum(piece['steps'] for piece in pieces)==done['steps']
            steps+=done['steps']
            assert len(branch)==done['n']==len(prior)
            counter=Counter()
            for x,r in zip(prior,branch,strict=True):
                assert r['index']==x['index'] and r['usable'] in range(4)
                assert all(0<=z<=1 for z in r['gain']) and len(r['gain'])==3
                assert sum(r['gain'])<=1+1.e-8 and 0<=r['tokens']<=640*r['call'] and r['call']<=6
                assert r['arm']==(((x['scene']+counter[x['scene']])%2)^side)
                counter[x['scene']]+=1
            arms.append(branch)
        result=[paired(x,a,b) for x,a,b in zip(prior,*arms,strict=True)]
        history.extend(result)
        for s in (2*j,2*j+1):
            counts.append(cell([x for x in result if x['scene']==s]))
    cost.update(sim_steps=steps,judge_calls=2*len(history),model_calls=sum(x['call'] for x in history),
                generated_tokens=sum(x['tokens']+2 for x in history))
    assert [s['n'] for s in counts]==SIZES[:2*stages]
    return dict(scenes=counts,cost=cost,stages=stages)

if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
