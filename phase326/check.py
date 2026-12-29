"""Execute both real commands and a repeated original on the public-only channel."""
import os
from pathlib import Path
from core import Simulator
from common import OUT,load,save,stamp
from interface import items,initial,jobs,expected_prefix,record,snapshot
from generator import Generate

def rollout(sim,policy,b,h,arm):
    data=load(OUT/f'{b}.plan')['rows']
    group=items(b)
    obs=sim.send('start',[p for _,p in group],audit=False)
    states=[initial(o,i,h) for (i,_),o in zip(group,obs,strict=True)]
    prefix=[expected_prefix(r,arm) for r in data]
    for t in range(50):
        live=[i for i,s in enumerate(states) if not s['done']]
        if not live:break
        batch=[None]*len(states)
        ordinary=[]
        for i in live:
            s=states[i]
            r=data[i]
            assert s['uid']==r['uid'] and s['goal']==r['goal']
            if t<len(prefix[i]):
                assert r['menus'][t]==sorted(s['menu']) and r['full'][t]==s['full'][t]
                batch[i]=prefix[i][t]
            else:ordinary.append(i)
        if ordinary:
            acts=policy([states[i] for i in ordinary],'G',t)
            for i,a in zip(ordinary,acts,strict=True):batch[i]=a
        obs=sim.send('step',batch,audit=False)
        for i in live:
            record(states[i],batch[i],obs[i],t)
    out=[]
    for s,cmds in zip(states,prefix,strict=True):
        assert s['actions'][:len(cmds)]==cmds
        assert len(s['actions'])==50 or s['done']
        out.append(dict(snapshot(s),cut=len(cmds)))
    return dict(b=b,h=h,arm=arm,rows=out)

if __name__=='__main__':
    slot=os.environ['SLOT']
    side='57'.index(slot)
    assert all((OUT/f'{s}.start.ok').exists() for s in '57')
    actor=Generate()
    sim=Simulator()
    try:
        for b,h,arm in jobs(side):
            path=OUT/f'{b}.{h}.{arm}.play'
            if not path.exists():save(path,rollout(sim,actor,b,h,arm))
            z=load(path)
            assert (z['b'],z['h'],z['arm'])==(b,h,arm) and len(z['rows'])==8
            stamp('sealed',b,h,arm)
    finally:sim.close()
