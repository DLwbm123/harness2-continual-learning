from plan98 import ROOT,SEEDS,FEW,PAIR,TRIO,ARMS,world,stream,WORLDS
from material94 import labels,plans,revisions,DOMAIN
import sys
import json
import time


def tables(seed):
    return (plans if world(seed)=="bank" else revisions)(seed)


def generate(seed,y):
    return [dict(table=t,receipts=[t[y[i]] for i in ids])
            for t,ids in zip(tables(seed)[:-1],stream(seed),strict=True)]


if __name__=="__main__":
    assert sys.argv[1] in ("98","99")
    native=sys.argv[1]=="99"
    assert sys.argv[2:] in ([],["replicate"],["pair"],["trio"])
    folder=ROOT/"runs"/("phase"+sys.argv[1])
    folder.mkdir(exist_ok=True,parents=True)
    start=folder/"start"
    if not start.exists():
        start.write_text(str(time.time()))
    if len(sys.argv)==2:
        left=1797159143-float(start.read_text())
        print("budget left",int(left))
        assert left>=(750 if native else 520)
        arms=(TRIO if left>=980 else PAIR) if native else ARMS
    else:
        assert (sys.argv[2]=="replicate")== (not native)
        arms=(TRIO if sys.argv[2]=="trio" else PAIR) if native else ARMS
    seeds=FEW if native else SEEDS
    y={w:labels(w) for w in WORLDS}
    data=dict(seeds=seeds,arms=arms,books=[generate(s,y[world(s)]) for s in seeds])
    dest=folder/"inputs.json"
    dest.write_text(json.dumps(data,separators=(",",":"))+"\n")
    print(seeds,arms,dest.stat().st_size)
