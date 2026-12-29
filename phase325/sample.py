"""Only ordinary unprompted actor calls. Jobs receive no predictions or instructions from the ranking."""
from pathlib import Path
from tokenizers import Tokenizer
import os
from common import OUT
from practice import collect,wait
from replay import continuations
from actor import Engine
from core import Simulator as Ordinary
from bridge import Simulator

if __name__=='__main__':
    slot=os.environ['SLOT']
    side='57'.index(slot)
    unit=int(os.environ['UNIT'])
    assert unit in (0,1)
    if unit:
        for k in '57':assert wait(OUT/f'{k}.0.done')['ok']==1
    tok=Tokenizer.from_file('model/tokenizer.json')
    engine=Engine(slot,0)
    sim=Simulator() if unit else Ordinary()
    try:
        if unit:continuations(tok,engine,sim,side)
        else:collect(side,engine,sim,tok)
    finally:sim.close()
