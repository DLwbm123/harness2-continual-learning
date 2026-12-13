from plan109 import *
from material105 import pool,targets
from material106 import orders
import json
import time


def library(y,s):
    return [[[spread(b) for b in group] for group in topic] for topic in pool(y,s)]


if __name__=="__main__":
    out=storage(ROOT/"runs"/HERE.name)
    if not (out/"start").exists():
        (out/"start").write_text(str(time.time()))
    y=targets()
    probes=json.loads((ROOT/"runs/phase69/inputs.json").read_text())["test"]
    data=[dict(library=library(y,s),order=orders(s,y)[0]) for s in SEEDS]
    (out/"inputs.json").write_text(json.dumps(dict(probes=probes,schedules=data),separators=(",",":")))
