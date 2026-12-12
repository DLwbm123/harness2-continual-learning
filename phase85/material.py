"""Same history source as 80, new independent stream and queue seeds."""
from plan85 import ROOT,HERE,SEEDS,WORLDS,stream,world
from create80 import plans,revisions,labels,DOMAIN
import json
import time


def tables(seed):
    return plans(seed) if world(seed)=="bank" else revisions(seed)


def make(seed,y):
    return [dict(table=t,receipts=[t[y[i]] for i in batch])
            for t,batch in zip(tables(seed)[:-1],stream(seed),strict=True)]


def main():
    folder=ROOT/"runs"/HERE.name
    folder.mkdir(exist_ok=True,parents=True)
    if not (folder/"start").exists():
        (folder/"start").write_text(str(time.time()))
    gold={w:labels(w) for w in WORLDS}
    path=folder/"inputs.json"
    path.write_text(json.dumps([make(s,gold[world(s)]) for s in SEEDS],separators=(",",":"))+"\n")
    print(SEEDS,path.stat().st_size)


if __name__=="__main__":
    main()
