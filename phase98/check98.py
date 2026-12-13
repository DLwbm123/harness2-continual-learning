"""Synthetic data and an example where equal exchanges should change direction."""
from plan98 import stage,world,SEEDS,FEW,TRIO,PAIR,ARMS,SIZE,WORLDS,Allocator,stream
from rebalance98 import episode
from measure98 import analyze
from material98 import generate
import runpy
import torch

Simulated=runpy.run_path(str(stage(94)/"check.py"))["Simulated"]


def direction():
    rule=Allocator("swap",980)
    n=160
    gaps=list(range(n))
    feedback=dict(table=list(range(77)),receipts=[0]*n)
    for t in (1,2):
        pick,groups=rule.choose(t,gaps)
        rows=[[0,0 if i in pick else None,i,None,0,0] for i in range(n)]
        # Without group 3, four future requests are missed. All other omissions are harmless.
        pred=[[0]*n for _ in range(4)]
        pred[3][:4]=[1]*4
        rule.observe(t,rows,groups,[0]*n,pred if t==2 else [],feedback)
    rule.choose(3,gaps)
    a=rule.change
    assert a["destination"]==3 and a["count"]==a["m"]==2 and a["value"]>0


def test(arms,cached=None):
    native=arms!=ARMS
    seeds=FEW if native else SEEDS
    gold={w:[i%(77 if w=="bank" else 150) for i in range(SIZE[w])] for w in WORLDS}
    cost=dict(native=native,steps=[],seeds=list(seeds),arms=list(arms),parts=[],seconds=0.,peak=0)
    log=[]
    for seed in seeds:
        w=world(seed)
        source=Simulated(w,native)
        report=episode(source,arms,seed,generate(seed,gold[w]),log)
        cost["parts"].extend(source.parts)
        cost["steps"].append(report)
    ref=[r for r in cached if r[0] in FEW] if native else None
    result=analyze(log,cost,native,ref,gold)
    if native:
        assert result["passed"]["agreement"]
        for w in WORLDS:
            assert all(c["agreement"]==c["n"] for c in result["worlds"][w]["agreement"].values())
    result["cost"]=cost
    print("replayed",len(arms),len(log))
    return log,result


def main():
    torch.set_num_threads(2)
    direction()
    SIZE.update(bank=7*161,moving=7*182)
    cached,result=test(ARMS)
    _,two=test(PAIR,cached)
    _,three=test(TRIO,cached)
    return result,two,three


if __name__=="__main__":
    main()
