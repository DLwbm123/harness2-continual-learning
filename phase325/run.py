"""Each worker owns one GPU and uses its original single-process simulation interface."""
from pathlib import Path
import os
from common import stamp,save,load,OUT
from launcher import launch,environment

if __name__=='__main__':
    slot=os.environ['SLOT']
    environment(slot)
    assert 1<=len(os.sched_getaffinity(0))<=2
    assert load(Path('eligible.json'))==dict(complete=True,pass_local=False,pass_all=False)
    for unit in (0,1):
        os.environ['UNIT']=str(unit)
        key=f'{slot}.{unit}'
        launch(slot,'sample.py',key+'.sample')
        save(OUT/(key+'.done'),dict(ok=1))
        stamp('completed',unit)
