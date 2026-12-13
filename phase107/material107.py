"""Scoring side only. Learning and read-only evaluation share no feedback."""
from plan107 import *
from material102 import samples,targets,stream
from material106 import orders
import json
import time


def prepare(folder,seeds):
    dst=storage(ROOT/"runs"/folder.name)
    if not (dst/"start").exists():
        (dst/"start").write_text(str(time.time()))
    y=targets()
    probes=json.loads((ROOT/"runs/phase69/inputs.json").read_text())["test"]
    schedules=[]
    for rep,s in enumerate(seeds):
        ids=samples(y,rep)
        schedules.append(dict(blocks=stream(s,y),permutations=orders(s,y),check=[ids[d] for d in mix(s)]))
    assert {i for q in schedules for g in q["check"] for i in g}==set(range(D))
    (dst/"inputs.json").write_text(json.dumps(dict(schedules=schedules,probes=probes),separators=(",",":")))


if __name__=="__main__":
    prepare(HERE,SEEDS)
