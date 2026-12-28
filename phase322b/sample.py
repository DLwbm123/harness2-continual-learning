"""Only the initial actor and the suffix generator need a GPU, not the one-step comparison."""
from pathlib import Path
import os
from common import stamp,load,OUT
from core import Simulator as Original
from bridge import Simulator
from actor import Engine
from gather import collect
from verify import execute,wait

class Lazy:
    def __init__(self,slot):
        self.slot=slot
        self.spec=load(Path('template.json'))
        self.model=None

    def __getattr__(self,name):
        if name not in ('llm','make','current'):raise AttributeError(name)
        if self.model is None:
            stamp('loading for continuations')
            self.model=Engine(self.slot,0)
            assert self.spec==self.model.spec
        return getattr(self.model,name)

def smoke(side):
    """Confirm the cached reset and an independently opened copy agree on a training-only prefix."""
    name=load(Path('sets.json'))['A'][0][side*2]
    def get(sim):
        first,=sim.send('start',[name],audit=False)
        a=sorted(first[1])[0]
        nxt,=sim.send('step',[a],audit=False)
        return first,nxt
    fresh=Original()
    try:left=get(fresh)
    finally:fresh.close()
    sim=Simulator()
    try:
        assert get(sim)==left and get(sim)==left
        stamp('reset check passed')
        return sim
    except BaseException:
        sim.close()
        raise

def main():
    slot=os.environ['SLOT']
    side='57'.index(slot)
    unit=int(os.environ['UNIT'])
    if not unit:
        e=Engine(slot,0)
        sim=Original()
        try:collect(side,e,sim)
        finally:sim.close()
        return
    assert unit==1
    for h in '57':wait(OUT/f'{h}.0.done')
    sim=smoke(side)
    try:
        execute(side,Lazy(slot),sim)
    finally:sim.close()

if __name__=='__main__':main()
