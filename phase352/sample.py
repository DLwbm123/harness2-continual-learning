"""Run the original execution interface after all six weights are sealed."""
from io328 import *
import devices
from engine import Actor
from measure import ARMS
def evaluate(e):
    assert read('sealed')['models']==list(ARMS)
    data=read('cohort.json')
    os.environ['SEEDBLOCK']='246000000'
    for tag in ARMS:
        for panel,fs in [('new',(4,)),('old',(0,1,2,3))]:
            path=out(panel+tag)
            if path.exists():continue
            jobs=[(f,q,x,r)for f in fs for q,x in enumerate(data[f])for r in range(8 if f in (0,4) else 4)]
            result=e.play(jobs,tag,'plain')
            assert len(result)==(72 if panel=='new' else 80)
            assert all((u['q'],u['rep'],u['f'])==(q,r,f) and not u['trigger'] and all(not z['m']for z in u['rows'])
                   for u,(f,q,x,r)in zip(result,jobs,strict=True))
            save(path,result)
            log('checked',tag,panel,len(result))


if __name__=='__main__':
    e=Actor()
    try:evaluate(e)
    finally:e.sim.close()

