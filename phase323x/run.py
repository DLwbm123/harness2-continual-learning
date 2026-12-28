"""Two workers. Finish all counterfactual steps before generation; finish every draw before replay."""
import os,time
from pathlib import Path
from launcher import launch,environment
from common import OUT,load,stamp,save

def wait(files):
    while not all(p.exists() for p in files):
        if time.time()>int(Path('deadline').read_text())-180:raise TimeoutError('barrier')
        time.sleep(4.)

def main():
    slot=os.environ['SLOT']
    environment(slot)
    assert len(os.sched_getaffinity(0))<=2
    assert load(Path('eligible.json'))==dict(complete=True,pass_all=False)
    assert (OUT/'fixed').is_file()
    for j in ((3,5) if slot=='5' else (4,)):
        os.environ.update(LEVEL=str(j),ARM='1')
        launch(slot,'update.py',f'{j}.local')
    wait([OUT/f'{j}.local.ok' for j in (3,4,5)])
    launch(slot,'sample.py',slot+'.draw')
    wait([OUT/f'{s}.draw.ok' for s in '57'])
    launch(slot,'review.py',slot+'.step')
    save(OUT/(slot+'.1.done'),dict(ok=1,at=time.time()))
    stamp('finished')

if __name__=='__main__':main()
