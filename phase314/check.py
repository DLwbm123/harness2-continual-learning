"""One locked batch, same task order and fallback stream as the previous replay."""
import os
from pathlib import Path
import time
from admit import wait_for_room
from common import BUDGET,OUT,load,save,stamp

def main():
    when=time.time()
    slot=os.environ['SLOT']
    assert slot in ('5','7') and all((OUT/(s+'.trained')).exists() for s in ('5','7'))
    changed=any(load(OUT/(slot+'.'+str(i)+'.update'))['update'] for i in (0,1))
    os.environ['CELL']=slot if changed else 'B'
    from core import Simulator
    from generator import Generate
    from measure import play,KEYS
    wait_for_room(BUDGET)
    agent=Generate()
    m=load(Path('cohort.json'))
    items=[(m[f]['held'][i],f'{f}/held/{i}') for i in range(2) for f in range(6)][:8]
    sim=Simulator()
    try:
        rows=play(sim,'G',agent,items,0)
    finally:
        sim.close()
    assert len(rows)==8
    metrics=[dict(zip(KEYS,r['metrics'],strict=True)) for r in rows]
    audit=[dict(id=r['id'],**{k:met[k] for k in ('win','steps','outputs','fallback')})
           for r,met in zip(rows,metrics,strict=True)]
    save(OUT/(slot+'.score'),dict(rows=audit,seconds=time.time()-when))
    stamp('evaluated',len(rows))

if __name__=='__main__':main()
