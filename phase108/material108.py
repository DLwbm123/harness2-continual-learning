"""Observer creates queues and orderings. The runner has no fine-grained labels."""
from plan108 import *
from material101 import targets,stream
from material106 import orders
import json
import time


def sequence(s,y):
    return [[spread(b) for b in unit] for unit in stream(s,y)]


if __name__=="__main__":
    dst=storage(ROOT/"runs"/HERE.name)
    if not (dst/"start").exists():
        (dst/"start").write_text(str(time.time()))
    y=targets()
    probes=json.loads((ROOT/"runs/phase69/inputs.json").read_text())["test"]
    schedules=[dict(blocks=sequence(s,y),permutations=orders(s,y)) for s in SEEDS]
    (dst/"inputs.json").write_text(json.dumps(dict(schedules=schedules,probes=probes),separators=(",",":")))
