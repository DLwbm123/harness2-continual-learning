"""Generate the order on the scoring side only."""
from sequence import stage,ROOT,HERE,CASES
import sys
import json
import time
sys.path.insert(0,str(stage(65)))
from order import curriculum,plans


def labels():
    a=[]
    with (stage(58)/"recorded"/"decisions.jsonl").open() as f:
        for _ in range(9048):
            a.append(json.loads(next(f))["target"])
    return a


def make(y,seed,revision):
    order,_,_=curriculum(list(range(len(y))),y,seed)
    return [dict(ids=batch,table=t,receipt=[t[y[j]] for j in batch])
            for batch,t in zip(order,plans(revision,14),strict=True)]


def material():
    p=ROOT/"runs"/HERE.name
    p.mkdir(parents=True,exist_ok=True)
    if not (p/"start").exists():
        (p/"start").write_text(str(time.time()))
    y=labels()
    streams=[make(y,*case) for case in CASES]
    out=p/"inputs.json"
    out.write_text(json.dumps(streams,separators=(",",":"))+"\n")
    print(len(streams),len(streams[0]),len(y),out.stat().st_size)


if __name__=="__main__":
    material()
