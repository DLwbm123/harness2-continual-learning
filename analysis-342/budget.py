"""Bound the number of primitive actions per stage. Keep complete 32-trajectory groups."""
from variants import extra
from summarize import delta
from statistics import mean
from pathlib import Path
import json,math

def modify(text):
    text=extra(text)
    def swap(a,b):
        nonlocal text
        assert text.count(a)==1
        text=text.replace(a,b)
    swap("('uniform','random','once'","('shift','uniform','random','once'")
    swap('    actions=0','    actions=0\n    cost=[]\n    used_batches=[]')
    swap('        for u in range(U):',"""        start_actions=actions
        capacity=200*32*L*n
        for u in range(capacity//32+1):
            if capacity-(actions-start_actions)<32*L*n:break""")
    swap('                            steps.append(', """                            if variant=='shift' and w<g:act=(act+1)%A
                            steps.append(""")
    swap('        reached+=int(hit is not None)',"""        cost.append(actions-start_actions)
        assert capacity-32*L*n < cost[-1] <= capacity
        used_batches.append(u)
        reached+=int(hit is not None)""")
    swap('        upd.append(hit if hit else U);first.append(info/U)',
         '        upd.append(hit if hit else u);first.append(info/u)')
    swap('    return dict(actions=actions,',"""    return dict(stage_actions=cost,stages=used_batches,total_updates=sum(used_batches),actions=actions,""")
    compile(text,'input.py','exec')
    return text

arms=('full','kl_base','shift','random')
def grid():
    return [dict(name=f'{int(sp)}_{mode}_{seed}',job=[mode,seed,200,sp,.003,.3])
            for seed in range(600,620) for mode in arms for sp in (True,False)]

def calculate(rows):
    cases={(a,i,v):x for a,i,n,v,x in rows if n==200}
    assert len(cases)==len(rows)==160
    results={}
    for v,tag in [(1,'sparse'),(0,'progress')]:
        def items(a):return [cases[a,i,v] for i in range(600,620)]
        for a in arms:
            for x in items(a):
                assert len(x['stage_actions'])==len(x['stages'])==8
                assert all(math.isfinite(n) for x0 in x.values() for n in (x0 if isinstance(x0,list) else [x0]))
                assert sum(x['stage_actions'])==x['actions'] and .995*288000 < x['actions'] <= 288000
                assert sum(x['stages'])==x['total_updates']
                assert 0<=x['final']<=1
        avg={a:{k:mean(x[k] for x in items(a)) for k in
                 ('actions','total_updates','info','learned','forget','final','post_last')} for a in arms}
        pairs={a:delta([b['final']-c['final'] for b,c in zip(items('full'),items(a))]) for a in arms[1:]}
        results[tag]=dict(metrics=avg,vs=pairs)
    return results

if __name__=='__main__':
    r=Path(__file__).resolve().parent/'recorded'
    y=calculate(json.loads((r/'costs.json').read_text()))
    assert y==json.loads((r/'budget.json').read_text())
    print(json.dumps(y,indent=2))
