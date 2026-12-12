"""Only identifiers of routes returned by the environment enter the stream."""
from setup74 import stage,SEEDS,sequence,HERE,ROOT
from time import time
import json
import sys
sys.path.insert(0,str(stage(58)))
from catalog import plans


def labels():
    with (stage(58)/"recorded"/"decisions.jsonl").open() as f:
        return [json.loads(next(f))["target"] for _ in range(9048)]


def generate(y,s):
    return [dict(table=table,receipts=[table[y[i]] for i in ids])
            for table,ids in zip(plans(s)[:-1],sequence(s),strict=True)]


def main():
    src=ROOT/"runs"/HERE.name
    src.mkdir(parents=True,exist_ok=True)
    if not (src/"start").exists():
        (src/"start").write_text(str(time()))
    y=labels()
    p=src/"inputs.json"
    p.write_text(json.dumps([generate(y,s) for s in SEEDS],separators=(",",":"))+"\n")
    print(len(SEEDS),p.stat().st_size)


if __name__=="__main__":
    main()
