"""Random, small representations and synthetic receipts only."""
from plan96 import FEW,SEEDS,SIZE,world
from material94 import generate
from transfer96 import run_order
from measure96 import analyze
from plan96 import stage
import runpy
helpers=runpy.run_path(str(stage(94)/"check.py"))
Simulated=helpers["Simulated"]
simulate=helpers["simulate"]
import torch


def test(native,old,gold):
    seeds=FEW if native else SEEDS
    prior=[r for r in old if r[0] in seeds]
    it=iter(prior)
    cost=dict(seeds=list(seeds),native=native,parts=[],steps=[],peak=0,seconds=0.)
    log=[]
    for s in seeds:
        w=world(s)
        source=Simulated(w,native)
        book=generate(s,gold[w])
        steps=run_order(source,s,book,log,it)
        cost["parts"].extend(source.parts)
        cost["steps"].append(steps)
    assert next(it,None) is None
    out=analyze(log,cost,native,prior,gold)
    if native:
        assert out["passed"]["agreement"]
        assert all(c["now"]==c["now_n"] and c["future"]==c["future_n"]
                   for d in out["worlds"].values() for c in d["agreement"].values())
    out["cost"]=cost
    print("matched",len(log),len(cost["parts"]))
    return log,out


def main():
    torch.set_num_threads(2)
    SIZE.update(bank=7*161,moving=7*182)
    old,_,gold=simulate(False)
    rows,report=test(False,old,gold)
    _,actual=test(True,rows,gold)
    return report,actual


if __name__=="__main__":
    main()
