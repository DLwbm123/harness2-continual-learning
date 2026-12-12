"""Create 14 arrivals on the development side. The stream of cohorts stays private to scoring."""
from pathlib import Path
from collections import Counter
import time
import random
import json
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from catalog import plans,canonical


def curriculum(ids,labels,seed=650):
    rng=random.Random(seed)
    tasks=list(range(77))
    rng.shuffle(tasks)
    cohorts=[tasks[a:a+11] for a in range(0,77,11)]
    later=list(range(7))
    rng.shuffle(later)
    order=list(range(7))+later
    blocks=[[] for _ in order]
    for c in range(77):
        items=[i for i in ids if labels[i]==c]
        rng.shuffle(items)
        cut=3*len(items)//5
        t=tasks.index(c)//11
        blocks[t].extend(items[:cut])
        blocks[order.index(t,7)].extend(items[cut:])
    for t,b in enumerate(blocks):
        rng.shuffle(b)
        assert sorted({labels[i] for i in b})==sorted(cohorts[order[t]])
    flat=sum(blocks,[])
    assert sorted(flat)==sorted(ids) and len(set(flat))==len(ids)
    return blocks,cohorts,order


def prepare():
    import pyarrow.parquet as pq
    source=ROOT/"runs"/"phase58"
    out=ROOT/"runs"/HERE.name
    out.mkdir(exist_ok=True,parents=True)
    if not (out/"start").exists():
        (out/"start").write_text(str(time.time()))
    ref=json.loads((source/"reference.json").read_text())
    tags=json.loads((source/"inputs.json").read_text())["terms"]
    docs=pq.read_table(source/"train.parquet").to_pylist()
    assert [r["label"] for r in docs]==ref["labels"]
    blocks,cohorts,order=curriculum(ref["train"],ref["labels"])
    tables=plans(650,15)
    stream=[[dict(text=docs[i]["text"],receipt=tables[t][ref["labels"][i]]) for i in b]
            for t,b in enumerate(blocks)]
    test=[docs[i]["text"] for i in ref["test"]]
    assert len({canonical(t) for t in test+[r["text"] for b in stream for r in b]})==9972
    (out/"inputs.json").write_text(json.dumps(dict(terms=tags,train=stream,tables=tables[:-1],test=test))+"\n")
    (out/"reference.json").write_text(json.dumps(dict(train=sum(blocks,[]),test=ref["test"],labels=ref["labels"]))+"\n")
    print("sizes",list(map(len,stream)),"order",order,"dev",len(test))


if __name__=="__main__":
    prepare()
