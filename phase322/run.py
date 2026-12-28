"""Launch each worker once per part under the same original resource clock."""
from pathlib import Path
import os
from common import OUT,save,stamp
from launcher import environment,launch

if __name__=='__main__':
    slot=os.environ['SLOT']
    environment(slot)
    part=Path('part').read_text().strip()
    assert part in ('0','1') and 1<=len(os.sched_getaffinity(0))<=2
    stamp('part',part,'cpu',sorted(os.sched_getaffinity(0)))
    launch(slot,'sample.py',slot+'.'+part+'.sample')
    save(OUT/(slot+'.'+part+'.done'),dict(ok=1))
    stamp('complete',part)
