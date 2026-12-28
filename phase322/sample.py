"""Collect ordinary trajectories independently of any proposal or verification."""
import os
from pathlib import Path
from common import OUT,save,load,stamp
from core import Simulator
import actor

def collect(side,e,sim):
    split=load(Path('sets.json'))
    for f in range(6):
        for role in ('A','B'):
            if not split[role][f]:continue
            key=f'{role}{f}.{side}'
            path=OUT/(key+'.orig')
            n=(f*2+int(role=='B'))*2+side
            ids=split[role][f][side*2:side*2+2]
            assert len(set(ids))==2
            if not path.exists():
                actor.get_scenes=lambda j:[x for x in ids for _ in range(4)]
                actor.seed=lambda j,i,t,a:32241000+((n*8+i)*16+t)*3+a
                rows,stats,_=actor.run(e,sim,f,0)
                save(path,dict(batch=n,rows=rows,stats=stats))
            saved=load(path)
            assert saved['batch']==n and len(saved['rows'])==saved['stats']['eligible']
            stamp('batch',key,len(saved['rows']),saved['stats']['fallback'],saved['stats']['unaligned'])

def main():
    slot=os.environ['SLOT']
    side=['5','7'].index(slot)
    part=Path('part').read_text().strip()
    assert 1<=len(os.sched_getaffinity(0))<=2
    e=actor.Engine(slot,0)
    sim=Simulator()
    assert len(sim.pool)==1
    try:
        if part=='0':collect(side,e,sim)
        else:
            assert part=='1' and all((OUT/f'{slot}.0.done').exists() for slot in '57')
            from verify import execute
            execute(side,e,sim)
    finally:sim.close()

if __name__=='__main__':main()
