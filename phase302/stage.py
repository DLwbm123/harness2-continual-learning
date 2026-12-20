"""Inherit the fixed task data, simulator and evaluator from the preceding two runs."""
from pathlib import Path
import runpy
import sys
import shutil

def stage(source,target):
    here=Path(__file__).resolve().parent
    prior=here.parent/'phase301'
    runpy.run_path(str(prior/'stage.py'))['prepare'](source,target)
    for filename in ['actor.py','model.py','experiment.py','analysis.py','PLAN.md']:
        shutil.copyfile(here/filename,target/filename)
    for filename in ('start.sh','guard.py','run_stage.py'):
        s=(target/filename).read_text().replace('trial301','trial302').replace('14400','21600')
        s=s.replace('MIN_FREE=50000','MIN_FREE=54500').replace('free>50000','free>54500')
        s=s.replace('EXPECTED_BYTES=2000000000','EXPECTED_BYTES=3000000000')
        (target/filename).write_text(s)
    assert (target/'slow.py').exists()

if __name__=='__main__':
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
