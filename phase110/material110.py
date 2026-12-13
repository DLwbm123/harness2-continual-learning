from plan110 import *
from material106 import orders
from material101 import targets,stream
import json
import time


if __name__=="__main__":
    dst=storage(ROOT/"runs"/HERE.name)
    if not (dst/"start").exists():
        (dst/"start").write_text(str(time.time()))
    y=targets()
    probes=json.loads((ROOT/"runs/phase69/inputs.json").read_text())["test"]
    schedules=[dict(blocks=stream(s,y),permutations=orders(s,y)) for s in SEEDS]
    (dst/"inputs.json").write_text(json.dumps(dict(schedules=schedules,probes=probes),separators=(",",":")))
