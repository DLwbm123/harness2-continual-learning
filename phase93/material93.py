"""Prepare alternate future orders without recording source task identity."""
from policy93 import stage,HERE,ROOT,SEEDS,LENGTHS
from material88 import labels,make
import json
import time
import random
import os


def cases(y,seed):
    batches,groups,task,versions=make(y,seed,"pure")
    items=[b["ids"] for b in batches[14:]]
    out=[]
    for k,m in enumerate(LENGTHS):
        rng=random.Random(seed+93000+1000*k)
        chunks=[]
        for original in items:
            ids=original.copy()
            rng.shuffle(ids)
            left=0
            for i in range(1,len(ids)+1):
                if i==len(ids) or rng.random()<1./m:
                    chunks.append(ids[left:i])
                    left=i
        rng.shuffle(chunks)
        group=sum(chunks,[])
        assert len(group)==2748 and sorted(group)==sorted(sum(items,[]))
        out.append(group)
    return batches[:14],out,task,versions[14:16]


def main():
    assert not (ROOT/"runs"/"phase79"/"start").exists()
    if "SERIES_DEADLINE" in os.environ:
        assert int(os.environ["SERIES_DEADLINE"])-time.time()>=14100
    d=ROOT/"runs"/HERE.name
    d.mkdir(exist_ok=True,parents=True)
    if not (d/"start").exists():
        (d/"start").write_text(str(time.time()))
    y=labels()
    plans=[]
    for s in SEEDS:
        build,groups,_,_=cases(y,s)
        plans.append(dict(history=build,orders=groups))
    out=d/"inputs.json"
    out.write_text(json.dumps(plans,separators=(",",":"))+"\n")
    print(len(plans),len(LENGTHS),out.stat().st_size)


if __name__=="__main__":
    main()
