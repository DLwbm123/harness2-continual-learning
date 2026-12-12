"""Prepare receipt histories, without shipping intent labels or the last future table."""
from setup80 import HERE,ROOT,stage,corpus,stream,SEEDS,SIZE,WORLDS
import sys
import json
import time
sys.path.insert(0,str(stage(69)))
from multisource import revisions,DOMAIN
from catalog import plans


def labels(which):
    with (stage(64 if which=="bank" else 69)/"recorded"/"decisions.jsonl").open() as f:
        return [json.loads(next(f))["target"] for _ in range(SIZE[which])]


def tables(seed):
    return plans(seed) if corpus(seed)=="bank" else revisions(seed)


def generate(seed,y):
    return [dict(table=p,receipts=[p[y[i]] for i in ids]) for p,ids in zip(tables(seed)[:-1],stream(seed),strict=True)]


def main():
    d=ROOT/"runs"/HERE.name
    d.mkdir(exist_ok=True,parents=True)
    if not (d/"start").exists():
        (d/"start").write_text(str(time.time()))
    y={w:labels(w) for w in WORLDS}
    out=d/"inputs.json"
    out.write_text(json.dumps([generate(s,y[corpus(s)]) for s in SEEDS],separators=(",",":"))+"\n")
    print(len(SEEDS),out.stat().st_size)


if __name__=="__main__":
    main()
