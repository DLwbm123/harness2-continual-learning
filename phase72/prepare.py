"""Tasks and target labels are private to stream preparation and scoring."""
from config import stage,ROOT,HERE,SEEDS,WORLDS
import random
import time
import sys
import json
sys.path.insert(0,str(stage(58)))
from catalog import plans


def labels():
    with (stage(58)/"recorded"/"decisions.jsonl").open() as f:
        return [json.loads(next(f))["target"] for _ in range(9048)]


def partition(y,seed,mixed):
    rng=random.Random(seed)
    names=list(range(77))
    rng.shuffle(names)
    category=[names.index(i)//11 for i in range(77)]
    pieces=[[[] for _ in range(7)] for _ in range(3)]
    for i in range(77):
        ids=[j for j,a in enumerate(y) if a==i]
        rng.shuffle(ids)
        cuts=(0,4*len(ids)//10,7*len(ids)//10,len(ids))
        for t in range(3):
            pieces[t][category[i]].extend(ids[cuts[t]:cuts[t+1]])
    twist=random.Random(3000+seed)
    chunks=[]
    groups=[]
    for t,items in enumerate(pieces):
        order=list(range(7))
        rng.shuffle(order)
        units=[items[h] for h in order]
        for u in units:
            rng.shuffle(u)
        if mixed and t:
            give=[u[:len(u)//4] for u in units]
            units=[u[len(u)//4:]+give[(i+1)%7] for i,u in enumerate(units)]
            for u in units:
                twist.shuffle(u)
        chunks.extend(units)
        groups.extend(order)
    assert sorted(sum(chunks,[]))==list(range(len(y)))
    return chunks,groups,category


def make(y,seed,world):
    ids,groups,category=partition(y,seed,world=="mixed")
    tables=plans(seed+1000,22)
    return [dict(ids=batch,table=t,receipt=[t[y[j]] for j in batch])
            for batch,t in zip(ids,tables[:-1],strict=True)],groups,category,tables


def main():
    out=ROOT/"runs"/HERE.name
    out.mkdir(parents=True,exist_ok=True)
    if not (out/"start").exists():
        (out/"start").write_text(str(time.time()))
    y=labels()
    streams=[[make(y,i,w)[0] for i in SEEDS] for w in WORLDS]
    f=out/"inputs.json"
    f.write_text(json.dumps(streams,separators=(",",":"))+"\n")
    print(len(streams),len(streams[0]),len(streams[0][0]),f.stat().st_size)


if __name__=="__main__":
    main()
