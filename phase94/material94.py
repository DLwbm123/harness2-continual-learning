"""Build only the train-stream receipts. Never transfer the labels or final route."""
from plan94 import ROOT,SEEDS,PAIRS,FEW,stream,world,WORLDS
from create80 import labels,plans,revisions,DOMAIN
import sys
import json
import time


def tables(seed):
    return (plans if world(seed)=="bank" else revisions)(seed)


def generate(seed,y):
    return [dict(table=t,receipts=[t[y[i]] for i in ids])
            for t,ids in zip(tables(seed)[:-1],stream(seed),strict=True)]


def prepare(folder,seeds):
    y={w:labels(w) for w in WORLDS}
    out=folder/"inputs.json"
    d=dict(seeds=seeds,books=[generate(s,y[world(s)]) for s in seeds])
    out.write_text(json.dumps(d,separators=(",",":"))+"\n")
    print(seeds,out.stat().st_size)


def main():
    assert sys.argv[1:] in ([],["95"],["95","full"],["95","one"])
    native=len(sys.argv)>1
    folder=ROOT/"runs"/("phase95" if native else "phase94")
    folder.mkdir(exist_ok=True,parents=True)
    start=folder/"start"
    if not start.exists():
        start.write_text(str(time.time()))
    seeds=SEEDS
    if native:
        # A replication can explicitly match the run size in the published metadata.
        if len(sys.argv)==3:
            seeds=PAIRS if sys.argv[2]=="full" else FEW
        else:
            assert (ROOT/"runs"/"phase94"/"start").is_file()
            left=1797159143.-float(start.read_text())
            print("time left",int(left))
            assert left>=1350
            seeds=PAIRS if left>=2500 else FEW
    prepare(folder,seeds)


if __name__=="__main__":
    main()
