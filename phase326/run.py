"""No native grading subprocess before the discovery and continuation actors have both exited."""
from pathlib import Path
import os,time
from common import stamp,save,load,OUT
from launcher import environment,launch

def wait(name):
    while not all((OUT/(s+'.'+name+'.ok')).is_file() for s in '57'):
        if time.time()>int(Path('deadline').read_text())-180:raise TimeoutError('peer')
        time.sleep(3.)

if __name__=='__main__':
    slot=os.environ['SLOT']
    environment(slot)
    assert 1<=len(os.sched_getaffinity(0))<=2 and load(Path('split.info'))['excluded']==594
    os.environ.update(AT='0',CELL='B',LABEL='a'+slot)
    launch(slot,'sample.py',slot+'.start')
    wait('start')
    os.environ.update(LABEL='b'+slot)
    launch(slot,'check.py',slot+'.finish')
    wait('finish')
    launch(slot,'review.py',slot+'.end')
    save(OUT/(slot+'.1.done'),dict(ok=1,at=time.time()))
    stamp('complete')
