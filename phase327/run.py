"""Exactly two workers. Barrier between generation, measured effects, fitting and fresh probes."""
from pathlib import Path
import os
from common import OUT,save,stamp,load
from bank import ready,batches,evidence
from launcher import launch,environment

def stage(slot,u):
    key='abc'[u]
    os.environ['UNIT']=str(u)
    launch(slot,'sample.py',slot+'.'+key)
    ready([OUT/f'{s}.{key}.ok' for s in '57'])

def main():
    slot=os.environ['SLOT']
    environment(slot)
    assert 1<=len(os.sched_getaffinity(0))<=2
    os.environ.update(LEVEL='1',ARM='0')
    stage(slot,0)
    stage(slot,1)
    if slot=='5':
        from tokenizers import Tokenizer
        tok=Tokenizer.from_file('model/tokenizer.json')
        bank,_,counts=batches(False,tok)
        result=evidence(bank)
        save(OUT/'results',result)
        stamp('coverage',result['gate'],counts)
    ready([OUT/'results'])
    ok=load(OUT/'results')['gate']['admitted']
    if ok:
        if slot=='5':launch(slot,'update.py','trained')
        ready([OUT/'trained.ok'])
        stage(slot,2)
        launch(slot,'check.py',slot+'.check')
    save(OUT/f'{slot}.1.done',dict(ok=1,trained=ok))
    stamp('complete',int(ok))

if __name__=='__main__':main()
