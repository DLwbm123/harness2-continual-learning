"""Offline construction. The validation request embeddings already exist."""
from plan104 import *
from material101 import targets,stream
import time
import json


def prepare(here,seeds):
    directory=storage(ROOT/"runs"/here.name)
    if not (directory/"start").exists():
        (directory/"start").write_text(str(time.time()))
    y=targets()
    terms=json.loads((ROOT/"runs/phase69/inputs.json").read_text())["terms"]
    assert len(set(terms))==K
    inputs=dict(terms=terms,streams=[stream(s,y) for s in seeds])
    (directory/"inputs.json").write_text(json.dumps(inputs,separators=(",",":")))
    print(len(inputs["streams"]),len(terms))


if __name__=="__main__":
    prepare(HERE,SEEDS)
