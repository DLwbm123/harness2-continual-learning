"""The two end conditions must exactly reproduce the original predictions."""
from plan100 import SEEDS,world,stage
from ablate100 import replay
from assess import score
from material94 import generate
from plan94 import SIZE
import torch
import runpy


def main():
    torch.set_num_threads(2)
    SIZE.update(bank=7*161,moving=7*182)
    helpers=runpy.run_path(str(stage(94)/"check.py"))
    old,_,gold=helpers["simulate"](False)
    history=iter(old)
    steps=[]
    out=[]
    for seed in SEEDS:
        w=world(seed)
        source=helpers["Simulated"](w,False)
        steps.append(replay(seed,source,generate(seed,gold[w]),history,out))
    assert next(history,None) is None
    cost=dict(seeds=list(SEEDS),steps=steps,seconds=0.,peak=0)
    s=score(out,cost,old,gold)
    s["cost"]=cost
    print("matched synthetic predictions",len(out))
    return s


if __name__=="__main__":
    main()
