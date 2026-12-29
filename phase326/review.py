"""A separate post-execution scorer. Never creates any model, new command or action preference."""
import os
from common import OUT,save,load,stamp
from receiver import Simulator
from interface import jobs,items,expected_prefix

def assess(sim,b,h,arm):
    rows=load(OUT/f'{b}.{h}.{arm}.play')['rows']
    planned=load(OUT/f'{b}.plan')['rows']
    observed=sim.send('start',[p for uid,p in items(b)],audit=True)
    wins=[0]*8
    lengths=[len(r['actions']) for r in rows]
    for r,origin in zip(rows,planned,strict=True):
        prefix=expected_prefix(origin,arm)
        assert r['uid']==origin['uid'] and r['cut']==len(prefix)
        assert r['actions'][:len(prefix)]==prefix and r['full'][:len(prefix)]==origin['full'][:len(prefix)]
    for t in range(max(lengths)):
        batch=[None]*8
        for i,row in enumerate(rows):
            if t>=lengths[i]:continue
            o=observed[i]
            assert o is not None and row['full'][t]==o[0] and row['menus'][t]==sorted(o[1])
            a=row['actions'][t]
            assert a in o[1]
            batch[i]=a
        out=sim.send('step',batch,audit=True)
        for i,a in enumerate(batch):
            if a is None:continue
            after,won=out[i]
            r=rows[i]
            if after is None:
                assert t+1==lengths[i] and r['done'] and isinstance(won,bool)
                wins[i]=int(won)
            else:
                assert won is None and r['full'][t+1]==after[0]
                if t+1==lengths[i]:assert not r['done'] and t==49
            observed[i]=after
    return [dict(uid=r['uid'],win=w,steps=n,forced=r['cut'],outputs=r['stats'].get('outputs',0),
                 fallback=r['stats'].get('fallback',0),tries=r['stats'].get('tries',0))
            for r,w,n in zip(rows,wins,lengths,strict=True)]

if __name__=='__main__':
    side='57'.index(os.environ['SLOT'])
    assert all((OUT/f'{s}.finish.ok').exists() for s in '57')
    assert len(list(OUT.glob('*.play')))==30
    sim=Simulator()
    try:
        for b,h,arm in jobs(side):
            path=OUT/f'{b}.{h}.{arm}.grade'
            if not path.exists():save(path,assess(sim,b,h,arm))
            assert [v['uid'] for v in load(path)]==[uid for uid,_ in items(b)]
            stamp('validated',b,h,arm)
    finally:sim.close()
