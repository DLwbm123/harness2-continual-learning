"""Use reference labels to construct the flows. No task indicators or fine labels in the payload."""
from plan84 import SEEDS,SCENES,HERE,ROOT,stage
import sys
import json
import random
import time
sys.path.insert(0,str(stage(72)))
from prepare import partition,labels,plans


def make(y,seed,w):
    assert w in SCENES
    ids,groups,cohort=partition(y,seed,w=="pair")
    if w=="three":
        rng=random.Random(4000+seed)
        for start in (7,14):
            src=ids[start:start+7]
            a,b,stay=[],[],[]
            for row in src:
                m=len(row)//4
                a.append(row[:m])
                b.append(row[m:2*m])
                stay.append(row[2*m:])
            for h in range(7):
                row=stay[h]+a[(h+1)%7]+b[(h+2)%7]
                rng.shuffle(row)
                ids[start+h]=row
    assert sorted(sum(ids,[]))==list(range(9048))
    tables=plans(seed+1000,22)
    batches=[dict(ids=items,table=tab,receipt=[tab[y[j]] for j in items])
             for items,tab in zip(ids,tables[:-1],strict=True)]
    return batches,groups,cohort,tables


def main():
    dest=ROOT/"runs"/HERE.name
    dest.mkdir(exist_ok=True,parents=True)
    if not (dest/"start").exists():
        (dest/"start").write_text(str(time.time()))
    prev=json.loads((stage(76)/"recorded"/"summary.json").read_text())
    assert prev["passed"]["fidelity"]
    gold=labels()
    data=[[make(gold,i,w)[0] for i in SEEDS] for w in SCENES]
    path=dest/"inputs.json"
    path.write_text(json.dumps(data,separators=(",",":"))+"\n")
    print(len(data),len(data[0]),path.stat().st_size)


if __name__=="__main__":
    main()
