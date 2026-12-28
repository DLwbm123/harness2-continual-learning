"""Sealed whole-problem evaluation of a single model. No learned memory in the actor."""
import os,time
from pathlib import Path
from common import BUDGET,OUT,load,save,stamp,tag
from admit import wait_for_room
from rules import ARMS,schedule,label,order

def main():
    slot,arm=os.environ['SLOT'],os.environ['ARM']
    at,stream=int(os.environ['AT']),int(os.environ['STREAM'])
    name=os.environ['LABEL']
    assert name==label(arm,at,stream) and (arm,at,stream) in schedule(slot)
    assert all((OUT/(s+'.trained')).exists() for s in ARMS)
    changed=any(load(OUT/(tag(slot,j)+'.update'))['update'] for j in range(at))
    os.environ['CELL']=arm if changed else 'B'
    from receiver import Simulator
    from generator import Generate
    from measure import play,KEYS
    wait_for_room(BUDGET)
    agent=Generate()
    dev=load(Path('dev.json'))
    items=[(dev[f][i],b) for b,(f,i) in enumerate(order())]
    assert len({k for k,_ in items})==24
    if at==2:items=items[:8]
    sim=Simulator()
    try:
        for base in range(0,len(items),8):
            path=OUT/f'{name}.{base}.audit'
            jobs=items[base:base+8]
            if path.exists():
                assert [r['id'] for r in load(path)['rows']]==[b for _,b in jobs]
                continue
            when=time.time()
            rows=play(sim,'G',agent,jobs,base)
            assert len(rows)==8
            report=[]
            for r in rows:
                metrics=dict(zip(KEYS,r['metrics'],strict=True))
                z=dict(id=r['id'],**{k:metrics[k] for k in ('win','steps','outputs','tries','fallback','offer')})
                if arm=='4':z['exposed']=r['exposed']
                report.append(z)
            save(path,dict(rows=report,seconds=time.time()-when))
            stamp('block',name,base+8,len(items))
    finally:sim.close()

if __name__=='__main__':main()
