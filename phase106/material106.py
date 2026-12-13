"""The learner sees public row IDs in arrival order, with no validation metadata."""
from plan106 import *
from material101 import targets,by_domain,stream
import random
import json
import time


def orders(seed,y):
    groups=by_domain(y[N:])
    rnd=random.Random(seed+31000)
    for ids in groups:
        rnd.shuffle(ids)
    rnd.shuffle(groups)
    runs=[ids[i:i+32] for ids in groups for i in range(0,len(ids),32)]
    rnd.shuffle(runs)
    orders=[sum(groups,[]),sum(runs,[]),rnd.sample(range(D),D)]
    assert all(sorted(s)==list(range(D)) for s in orders)
    return orders


def prepare(folder,seeds):
    dst=storage(ROOT/"runs"/folder.name)
    if not (dst/"start").exists():
        (dst/"start").write_text(str(time.time()))
    y=targets()
    data=[dict(blocks=stream(s,y),permutations=orders(s,y)) for s in seeds]
    (dst/"inputs.json").write_text(json.dumps(data,separators=(",",":")))


if __name__=="__main__":
    prepare(HERE,SEEDS)
