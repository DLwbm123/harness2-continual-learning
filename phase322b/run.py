"""Two independent local streams with one absolute wall clock."""
import os
from pathlib import Path
from common import OUT,save,stamp
from launcher import environment,launch

if __name__=='__main__':
    slot=os.environ['SLOT']
    environment(slot)
    assert 1<=len(os.sched_getaffinity(0))<=2
    stamp('cpu',sorted(os.sched_getaffinity(0)))
    for unit in (0,1):
        os.environ['UNIT']=str(unit)
        launch(slot,'sample.py',f'{slot}.{unit}.sample')
        save(OUT/f'{slot}.{unit}.done',dict(ok=1))
        stamp('complete',unit)
