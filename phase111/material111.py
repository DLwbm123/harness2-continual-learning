from plan111 import *
from material108 import sequence,targets,orders
import json
import time


if __name__=="__main__":
    dst=storage(ROOT/"runs"/HERE.name)
    if not (dst/"start").exists():
        (dst/"start").write_text(str(time.time()))
    y=targets()
    probes=json.loads((ROOT/"runs/phase69/inputs.json").read_text())["test"]
    schedules=[dict(blocks=sequence(s,y),order=orders(s,y)[0]) for s in SEEDS]
    (dst/"inputs.json").write_text(json.dumps(dict(schedules=schedules,probes=probes),separators=(",",":")))
