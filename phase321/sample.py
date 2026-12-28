"""Replicate observed improvements with a new matched draw, exchanging logical arms."""
from pathlib import Path
import os
from common import load,save,stamp,OUT
from core import Simulator
from engine import Policy,wait,W
from branch import rollout
from freeze import prepare

def main():
    from tokenizers import Tokenizer
    assert 1<=len(os.sched_getaffinity(0))<=2
    h=['5','7'].index(os.environ['SLOT'])
    frozen,cases=prepare(Tokenizer.from_file('model/tokenizer.json'))
    assert frozen==load(Path('fixed.json'))
    cohort=frozen['plan']
    if not (OUT/f'side{h}.locked').exists():save(OUT/f'side{h}.locked',frozen)
    assert wait(OUT/f'side{1-h}.locked')==frozen
    stamp('fixed',len(cohort),'proposed',sum(x['pos'] for x in cohort))
    assert 0<len(cohort)<=229
    e=Policy()
    sim=Simulator()
    assert len(sim.pool)==1
    try:
        for j in range(2,6):
            rows=[x for x in cohort if x['stage']==j]
            if not rows:continue
            e.use(j)
            processed=0
            for t in range(0,len(rows),W):
                block=rows[t:t+W]
                path=OUT/f's{j}.{h}.{t}.part'
                arms=[x['arm']^h for x in block]
                if not path.exists():
                    result=rollout(sim,e,j,t,[cases[x['case']] for x in block],arms)
                    save(path,result)
                data=load(path)
                assert [r['arm'] for r in data['rows']]==arms
                processed+=len(block)
                stamp('replicated',j,processed,len(rows))
    finally:sim.close()
    stamp('complete')

if __name__=='__main__':main()
