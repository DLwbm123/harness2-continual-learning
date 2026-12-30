"""Read public timings and directional counts without the original assets."""
import json
from pathlib import Path
from collections import Counter
from math import isclose

def summarize(d):
    x=json.loads((d/'summary.json').read_text())
    z=json.loads((d/'retrospective.json').read_text())
    old=x['old']['bench'][0]
    batches=[old]+x['wide']['bench']
    best=min(batches[1:],key=lambda i:i['seconds'])
    assert best['n']==x['wide']['best']==x['live']['n']
    for i in batches:
        assert i['requests']==192 and i['prompt']==old['prompt']
        assert sum(i['batches'])==i['tokens']
        assert isclose(i['tps'],i['tokens']/i['seconds'])
    now=x['live'];s=x['step']
    assert now['episodes']==128 and now['groups']==s['questions']==32
    assert isclose(now['wall'],sum(now['timing'].values())+now['other'])
    cycle=x['timelarge']+x['timestep']-sum(r['seconds'] for r in batches[1:])
    assert isclose(cycle,x['estimate']['seconds'])
    assert x['estimate']['cycles_reserving_20pct']==int(86400*.8/cycle)
    assert s['mode']=='plain' and 0<=s['active']<=32
    delivered={j:sum((Counter(v) for k,v in z['repair'].items() if k.split('_')[2]==str(j)),Counter()) for j in (0,1)}
    assert sum(v['n'] for v in delivered.values())==1920
    return dict(speed=best['tps']/old['tps'],wall_ratio=old['seconds']/best['seconds'],
                active=s['active'],cycle_hours=cycle/3600,budget=int(86400*.8/cycle),
                hot_hours_100=(now['wall']+s['group_seconds'])/36,
                recomputed_hours_100=cycle/36,extrapolate_twice=cycle/18,repair=delivered)

if __name__=='__main__':
    print(json.dumps(summarize(Path(__file__).resolve().parent/'recorded'),indent=2))
