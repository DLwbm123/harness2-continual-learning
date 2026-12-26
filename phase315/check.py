"""Frozen development episodes. Save once per batch without sending any result into training."""
from pathlib import Path
import os
import time
from common import BUDGET,OUT,load,save,stamp
from admit import wait_for_room

def main():
    slot,stage,stream,label=[os.environ[k] for k in ('SLOT','AT','STREAM','LABEL')]
    assert int(stage) in (2,6) and int(stream) in (3128800,3129800)
    assert label==f'{slot}.{stage}.{stream}' and slot in ('5','7')
    assert all((OUT/(s+'.trained')).exists() for s in ('5','7'))
    changed=any(load(OUT/(slot+'.'+str(i)+'.update'))['update'] for i in range(int(stage)))
    os.environ['CELL']=slot if changed else 'B'
    from core import Simulator
    from generator import Generate
    from measure import play,KEYS
    wait_for_room(BUDGET)
    agent=Generate()
    m=load(Path('cohort.json'))
    items=[(m[f]['held'][i],f'{f}/held/{i}') for i in range(4) for f in range(6)]
    assert len({x[0] for x in items})==24
    sim=Simulator()
    try:
        for base in range(0,len(items),8):
            path=OUT/f'{label}.{base}.audit'
            chosen=items[base:base+8]
            if path.exists():
                assert [r['id'] for r in load(path)['rows']]==[i[1] for i in chosen]
                continue
            when=time.time()
            rows=play(sim,'G',agent,chosen,base)
            assert len(rows)==8
            metrics=[dict(zip(KEYS,r['metrics'],strict=True)) for r in rows]
            audit=[dict(id=r['id'],**{k:met[k] for k in ('win','steps','outputs','fallback','offer')})
                   for r,met in zip(rows,metrics,strict=True)]
            save(path,dict(rows=audit,seconds=time.time()-when))
            stamp('block',label,base+8,'of',len(items))
    finally:sim.close()

if __name__=='__main__':main()
