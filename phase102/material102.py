"""Controlled by the offline evaluator. All tags removed before inference."""
from plan102 import *
from material101 import by_domain,targets,stream
import json
import random
import time


def samples(y, rep):
    ids = []
    for d,g in enumerate(by_domain(y[N:])):
        random.Random(20260+d).shuffle(g)
        ids.append([g[i%len(g)] for i in range(rep*PER,(rep+1)*PER)])
    return ids


def prepare(where, seeds):
    out=storage(ROOT/"runs"/where.name)
    if not (out/"start").exists():
        (out/"start").write_text(str(time.time()))
    y=targets()
    probes=json.loads((ROOT/"runs/phase69/inputs.json").read_text())["test"]
    schedules=[]
    for rep,seed in enumerate(seeds):
        ids=samples(y,rep)
        schedules.append(dict(train=stream(seed,y),check=[ids[d] for d in mix(seed)]))
    assert {i for s in schedules for g in s["check"] for i in g}==set(range(D))
    data=dict(schedules=schedules,probes=probes)
    (out/"inputs.json").write_text(json.dumps(data,separators=(",",":")))
    print(len(schedules)*G,"streams",len(probes),"distinct evaluation requests")


if __name__=="__main__":
    prepare(HERE,SEEDS)
