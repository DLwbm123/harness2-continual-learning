"""A single unaided model starts each training episode with its original task."""
from io328 import *
import devices
from engine import Actor
from measure import ARMS

def main():
    assert read('sealed')['models']==list(ARMS)
    roots=read('cohort.json')
    os.environ['SEEDBLOCK']='210000000'
    sessions=[[(f,q,x,r) for f in fs for q,x in enumerate(roots[f]) for r in range(8 if f in (0,4) else 4)]
              for fs in ((4,),(0,1,2,3))]
    seeds=[f*100000+q*2000+r*200+3*t+j for items in sessions for f,q,_,r in items for t in range(16)for j in range(3)]
    assert len(seeds)==len(set(seeds))==152*16*3
    e=Actor()
    try:
        for tag in ARMS:
            for panel,items in zip(('new','old'),sessions,strict=True):
                f=out(panel+tag)
                if not f.exists():
                    data=e.play(items,tag,'plain')
                    assert all((v['q'],v['rep'],v['f'])==(q,r,family) and not v['trigger']
                            and all(not u['m'] for u in v['rows'])
                            for v,(family,q,_,r) in zip(data,items,strict=True))
                    save(f,data)
                log('checked',tag,panel,len(items))
    finally:e.sim.close()

if __name__=='__main__':main()
