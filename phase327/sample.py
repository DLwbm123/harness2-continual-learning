"""Collect online replies, independent short continuations, and post-freeze probe histories."""
from pathlib import Path
import os
from tokenizers import Tokenizer
import actor
from common import OUT,load,save,stamp
from bank import batches,split,prefix,sampled,lock
from decisions import schedule
from paths import follow
from alternate import proposal

def draw(side,probe,tok,e,sim):
    data=split(probe)
    for b in range(side,len(data)//2,2):
        base=prefix(probe,b)
        ids=data[2*b:2*b+2]
        path=OUT/(base+'.orig')
        if not path.exists():
            actor.get_scenes=lambda _: [r['source'] for r in ids for _ in range(4)]
            actor.seed=lambda f,i,t,k:32700000+int(probe)*10000+((b*8+i)*16+t)*3+k
            # The model is from stage one. Skip the optional zero-adapter shadow sampling.
            rows,stats,_=actor.run(e,sim,1,0)
            save(path,dict(b=b,probe=probe,rows=rows,stats=stats))
        stored=load(path)
        assert stored['b']==b and stored['probe']==probe
        bank,meta=sampled(probe,b,stored['rows'],ids,tok)
        lock(OUT/(base+'.pool'),meta)
        if not probe:
            for off in range(0,len(bank),8):
                path=OUT/f'{base}.{off}.alt'
                if not path.exists():save(path,proposal(e,bank[off:off+8]))
                assert len(load(path))==len(bank[off:off+8])
        stamp('sampled',base,len(bank))

def continue_pairs(side,tok,e,sim):
    bank,_,cost=batches(False,tok)
    stamp('available',len(bank),cost['sampled'])
    for h in (0,1):
        jobs=schedule(len(bank),side,h)
        for off in range(0,len(jobs),8):
            path=OUT/f'{side}.{h}.{off}.follow'
            group=jobs[off:off+8]
            if not path.exists():save(path,follow(sim,e,[(bank[i],a) for i,a in group],h))
            assert len(load(path)['rows'])==len(group)
            stamp('follow',h,off+len(group),len(jobs))

if __name__=='__main__':
    slot=os.environ['SLOT']
    side='57'.index(slot)
    unit=int(os.environ['UNIT'])
    assert unit in (0,1,2)
    if unit==1:assert all((OUT/(s+'.a.ok')).exists() for s in '57')
    if unit==2:assert (OUT/'trained.ok').exists() and load(OUT/'results')['gate']['admitted']
    tok=Tokenizer.from_file('model/tokenizer.json')
    e=actor.Engine(slot,1)
    if unit==1:from bridge import Simulator
    else:from core import Simulator
    sim=Simulator()
    try:
        if unit==1:continue_pairs(side,tok,e,sim)
        else:draw(side,unit==2,tok,e,sim)
    finally:sim.close()
