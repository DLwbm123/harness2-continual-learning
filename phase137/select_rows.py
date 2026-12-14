"""Use previously untouched dialogues without looking at the reference state."""
from pathlib import Path
from collections import defaultdict
import json
import time
import sys
from rules import NEW
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"runs"/"phase137"
sys.path.insert(0,str(ROOT/"phase114"))
from prepare import read,visible,schema,normalize


def key(c):
    return tuple(normalize(p[1]) for p in c["turns"])


def load(i):
    return json.loads((ROOT/f"runs/phase{i}/inputs.json").read_text())


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/"start").exists():
        (OUT/"start").write_text(str(time.time()))
    d=load(71)
    used={key(c) for b in d["batches"] for c in b["cases"]}|{key(c) for c in d["dev"]}
    for old in (114,120,123,125,128,131):
        used.update(key(c) for g in load(old)["groups"] for b in g for c in b)
    prev=load(134)
    used.update(key(c) for g in prev["fresh"] for b in g for c in b)
    learned={v[0]["spec"] for g in prev["archives"] for v in g}
    seen=set(used)
    specs,lookup=schema(read("schema"))
    assert specs==prev["specs"]
    pool=defaultdict(list)
    for i in range(1,128):
        for j,row in enumerate(read(f"dialogues_{i:03d}")):
            v=visible(row,specs,lookup)
            if v is None or key(v) in seen:
                continue
            seen.add(key(v))
            pool[v["spec"]].append((i,j,v))
    tasks=sorted([k for k,v in pool.items() if k not in learned and len(v)>=16],
                 key=lambda k:(-len(pool[k]),k))
    tasks.append(lookup["Events_2","FindEvents"])
    assert tuple(len(pool[k]) for k in tasks)==NEW
    assert all(len(pool[k])<=6 for k in learned-{tasks[-1]})
    fresh=[[v for i,j,v in pool[k]] for k in tasks]
    locs=[[[i,j,k,len(v["turns"])] for i,j,v in pool[k]] for k in tasks]
    distinct={key(c) for batch in fresh for c in batch}
    assert len(distinct)==sum(NEW) and distinct.isdisjoint(used)
    print([(specs[k]["service"],specs[k]["intent"],len(pool[k])) for k in tasks])
    for name,obj in (("inputs",dict(specs=specs,archives=prev["archives"],fresh=fresh)),("local_ids",locs)):
        (OUT/(name+".json")).write_text(json.dumps(obj,separators=(",",":"))+"\n")


if __name__=="__main__":
    prepare()
