"""Repetitions of a domain always supply disjoint support requests."""
from plan105 import *
from material101 import targets,by_domain,packet
import json
import random
import time


def pool(y,seed):
    groups=by_domain(y[:N])
    domain=[]
    for d in mix(seed):
        ids=random.Random(seed*100+d).sample(groups[d],9*128)
        domain.append([packet(ids[128*j:128*(j+1)],y,seed,9*d+j) for j in range(9)])
    for t in range(G):
        for h in LEVELS:
            blocks=itinerary(domain,t,h)
            rows=[i for b in blocks for p in b for i in p["ids"]]
            assert len(set(rows))==len(rows)==1280
            assert blocks[-2]==domain[t-1][0] and blocks[-1]==domain[t][0]
    return domain


if __name__=="__main__":
    out=storage(ROOT/"runs"/HERE.name)
    if not (out/"start").exists():
        (out/"start").write_text(str(time.time()))
    y=targets()
    data=dict(pools=[pool(y,s) for s in SEEDS])
    (out/"inputs.json").write_text(json.dumps(data,separators=(",",":")))
    print(len(data["pools"]),len(data["pools"][0]))
