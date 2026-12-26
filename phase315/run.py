"""Run matched streams. Share exactly the first online draw, when both policies are identical."""
import json
import os
import time
from pathlib import Path
from common import OUT,tag,save,stamp
from launcher import launch,environment

def barrier(paths):
    end=int(Path('deadline').read_text())-180
    begin=time.time()
    delay=2.
    while not all(p.exists() for p in paths):
        if time.time()>end:raise TimeoutError('deadline before peer finished')
        log=Path('resources.jsonl')
        if log.exists():
            records=log.read_text().splitlines()
            if len(records)>=2:
                last=json.loads(records[-2])
                if last['at']>=begin and any(last['exit'].values()):
                    raise RuntimeError('peer failed before barrier')
        time.sleep(delay)
        delay=min(delay*1.3,20.)

def main():
    slot=os.environ['SLOT']
    environment(slot)
    for j in range(6):
        os.environ['LEVEL']=str(j)
        key=tag(slot,j)
        if j==0 and slot=='7':
            barrier([OUT/'5.0.sample.ok'])
        else:
            launch(slot,'sample.py',key+'.sample')
        launch(slot,'update.py',key+'.update')
    trained=OUT/(slot+'.trained')
    if not trained.exists():save(trained,dict(at=time.time()))
    barrier([OUT/(s+'.trained') for s in ('5','7')])
    # No score is read until both learners and all their stages are sealed.
    for stream in (3128800,3129800):
        for stage in (2,6):
            label=f'{slot}.{stage}.{stream}'
            os.environ.update(AT=str(stage),STREAM=str(stream),LABEL=label)
            launch(slot,'check.py',label+'.score')
    save(OUT/(slot+'.done'),dict(at=time.time()))
    stamp('complete')

if __name__=='__main__':main()
