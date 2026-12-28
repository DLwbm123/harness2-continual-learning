"""One scheduler per physical GPU. No evaluation process exists until all training is sealed."""
import os,time
from pathlib import Path
from launcher import environment,launch
from common import OUT,save,stamp,tag,load
from rules import ARMS,schedule,label

def wait_for(peers):
    while not all(path.is_file() for path in peers):
        if time.time()>int(Path('deadline').read_text())-180:raise TimeoutError('barrier')
        time.sleep(3.)

def fit(slot,arm,j):
    os.environ.update(ARM=arm,LEVEL=str(j))
    key=tag(slot,j)
    if j:assert (OUT/(tag(slot,j-1)+'.update.ok')).exists()
    for proc in ('sample','review','update'):
        launch(slot,proc+'.py',key+'.'+proc)

def main():
    slot=os.environ['SLOT']
    environment(slot)
    assert 1<=len(os.sched_getaffinity(0))<=2
    assert load(Path('eligible.json'))['pass_all'] is True
    if slot=='5':fit(slot,'0',0)
    wait_for([OUT/'0.0.update.ok'])
    # Shared immutable stage 0. At later stages only the previous adapter from this arm is read.
    for arm in (('0','2') if slot=='5' else ('1','3')):
        for j in range(1,6):fit(slot,arm,j)
        frozen=OUT/(arm+'.trained')
        if not frozen.exists():save(frozen,dict(at=time.time()))
    wait_for([OUT/(a+'.trained') for a in ARMS])
    for arm,at,stream in schedule(slot):
        name=label(arm,at,stream)
        os.environ.update(ARM=arm,AT=str(at),STREAM=str(stream),LABEL=name)
        launch(slot,'check.py',name+'.score')
    save(OUT/(slot+'.1.done'),dict(ok=1,at=time.time()))
    stamp('complete')

if __name__=='__main__':main()
