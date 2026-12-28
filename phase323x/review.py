"""A separate process replays matching prompts and obtains one-step public opportunities."""
import os
from pathlib import Path
from bank import rebuild,ACTIVE
from common import OUT,load,save,stamp
from bridge import Simulator
from paths import one_step
from sample import jobs

def replay(sim,bank,side,j):
    requested=jobs(bank,j,side)
    results=[]
    for off in range(0,len(requested),8):
        byarm=[load(OUT/f'{j}.{side}.{a}.{off}.draw') for a in range(4)]
        path=OUT/f'{j}.{side}.{off}.step'
        if not path.exists():
            items=[]
            for (i,h),row in zip(requested[off:off+8],zip(*byarm,strict=True),strict=True):
                assert all((r['i'],r['h'])==(i,h) for r in row)
                c=bank[i]['case']
                # Replaying the original as well checks the saved opportunity even if all four fail.
                commands=tuple(dict.fromkeys([c['commands'][0]]+[r['cmd'] for r in row if r['cmd'] is not None]))
                assert set(commands)<=set(c['menus'][-1])
                items.append(dict(c,commands=commands))
            outcomes,steps=one_step(sim,load(Path('template.json')),items)
            data=[]
            for c,o,row in zip(items,outcomes,zip(*byarm,strict=True),strict=True):
                i,h=row[0]['i'],row[0]['h']
                ref=bank[i]['case']['commands']
                for cmd,hit in zip(c['commands'],o,strict=True):
                    if cmd in ref:assert hit==bank[i]['o'][ref.index(cmd)]
                ids=[c['commands'].index(x['cmd']) if x['cmd'] is not None else -1 for x in row]
                data.append(dict(i=i,h=h,cmd=ids,o=[o[k] if k>=0 else 0 for k in ids],
                                 tokens=[x['tokens'] for x in row],attempts=[x['attempts'] for x in row]))
            save(path,dict(data=data,steps=steps))
        results.extend(load(path)['data'])
        stamp('replayed',j,off+len(load(path)['data']),len(requested))
    assert [(r['i'],r['h']) for r in results]==requested

if __name__=='__main__':
    assert all((OUT/f'{slot}.draw.ok').exists() for slot in '57')
    bank,_,_=rebuild()
    sim=Simulator()
    try:
        for j in ACTIVE:replay(sim,bank,'57'.index(os.environ['SLOT']),j)
    finally:sim.close()
