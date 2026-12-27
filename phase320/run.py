"""One bounded model per device. Both children participate in the same paired study."""
import os
from common import stamp,OUT,save
from launcher import environment,launch

if __name__=='__main__':
    slot=os.environ['SLOT']
    environment(slot)
    assert 1<=len(os.sched_getaffinity(0))<=2
    stamp('cpu',sorted(os.sched_getaffinity(0)))
    launch(slot,'sample.py',slot+'.sample')
    save(OUT/(slot+'.done'),{'ok':1})
    stamp('complete')
