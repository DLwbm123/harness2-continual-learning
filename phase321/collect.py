"""Check selected sample counts and export no trajectories or prompt-level records."""
from collections import defaultdict
from pathlib import Path
import json,math
from selector import paired

OUT=Path('output')
def read(p):return json.loads(Path(p).read_text())

def values(rows):
    vals=[q['k']-q['u'] for q in rows]
    valid=[v if not row['cut'] else 0. for v,row in zip(vals,rows)]
    return dict(n=len(vals),sum=math.fsum(vals),squares=math.fsum(v*v for v in vals),
                plus=sum(x>1.e-10 for x in vals),minus=sum(x< -1.e-10 for x in vals),
                cut=sum(x['cut'] for x in rows),uncut_sum=math.fsum(valid),
                first=math.fsum(r['old'] for r in rows),
                improve_uncut=sum(v>1.e-10 for v in valid),
                decline_uncut=sum(v< -1.e-10 for v in valid))

def gather():
    t=read(Path('start'))
    end=read(Path('deadline'))
    events=[json.loads(line) for line in Path('resources.jsonl').read_text().splitlines()]
    assert end-t==21600 and t<=events[0]['at']<=events[-1]['at']<end
    assert read('guard.exit')==0 and events[-1]['exit']=={'5':0,'7':0}
    assert all(read(OUT/(k+'.done'))['ok']==1 for k in '57')
    cost=dict(disk_bytes=max(x['bytes'] for x in events),seconds=round(events[-1]['at']-t,1),
              memory_mib=[read(OUT/(k+'.sample.ok'))['sampled_peak_mib'] for k in '57'],
              sim_steps=0,model_calls=0,tokens=0)
    assert cost['disk_bytes']<5000000000
    fixed=read('fixed.json')
    assert all(read(OUT/f'side{h}.locked')==fixed for h in (0,1))
    groups=defaultdict(list)
    for j in range(2,6):
        rows=[x for x in fixed['plan'] if x['stage']==j]
        for start in range(0,len(rows),8):
            sides=[read(OUT/f's{j}.{i}.{start}.part') for i in (0,1)]
            cost['sim_steps']+=sum(x['steps'] for x in sides)
            for i,(r,a,b) in enumerate(zip(rows[start:start+8],*(x['rows'] for x in sides),strict=True),start):
                assert r['arm']==a['arm'] and r['pos']==int(r['old']>1.e-10)
                for x in (a,b):
                    assert x['usable'] in range(4) and len(x['gain'])==3
                    assert min(x['gain'])>=0 and sum(x['gain'])<=1+1.e-9
                    assert 0<=x['tokens']<=640*x['call'] and x['call']<=6
                q=paired(dict(index=i,old=r['old']),a,b)
                cost['model_calls']+=q['call']
                cost['tokens']+=q['tokens']
                groups[r['scene'],r['g'],r['pos']].append(q)
    results=[]
    for spec in fixed['strata']:
        s,g=spec['scene'],spec['g']
        pos=values(groups[s,g,1])
        ctrl=values(groups[s,g,0])
        assert pos['n']==spec['p'] and ctrl['n']==spec['m']
        results.append(dict(**spec,selected=pos,control=ctrl))
    assert sum(x['p']+x['m'] for x in results)==len(fixed['plan'])
    return dict(sizes=fixed['sizes'],strata=results,cost=cost)

if __name__=='__main__':print(json.dumps(gather(),allow_nan=False,separators=(',',':')))
