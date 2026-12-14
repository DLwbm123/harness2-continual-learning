"""Select fresh operation streams. Only evaluation locations stay in the local key file."""
from pathlib import Path
from collections import defaultdict
import random
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "phase134"
sys.path.insert(0, str(ROOT/"phase114"))
from prepare import visible, read, normalize, schema


def key(c):
    return tuple(normalize(p[1]) for p in c["turns"])


def load(i):
    return json.loads((ROOT/f"runs/phase{i}/inputs.json").read_text())


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT/"start").exists():
        (OUT/"start").write_text(str(time.time()))
    d = load(71)
    used = {key(c) for b in d["batches"] for c in b["cases"]} | {key(c) for c in d["dev"]}
    for old in (114,120,123,125,128,131):
        used.update(key(c) for g in load(old)["groups"] for b in g for c in b)
    seen = set(used)
    specs, lookup = schema(read("schema"))
    pool = defaultdict(list)
    for i in range(1,128):
        for j,row in enumerate(read(f"dialogues_{i:03d}")):
            v = visible(row,specs,lookup)
            if v is None:
                continue
            k = key(v)
            if k in seen:
                continue
            seen.add(k)
            b = specs[v["spec"]]
            pool[b["service"], b["intent"]].append((i,j,v))
    for task, rows in pool.items():
        random.Random("134-"+"-".join(task)).shuffle(rows)
    history=load(131)
    assert specs==history["specs"]
    archives=[[[x for x in task[8:16]] for task in group] for group in history["groups"]]
    fresh,locs=[],[]
    for c in range(2):
        group=[]
        for t,n in enumerate((64,64,16,9,32)):
            spec=archives[c][t][0]["spec"]
            info=specs[spec]
            k=(info["service"],info["intent"])
            assert len(pool[k])>=n
            part=pool[k][:n]
            del pool[k][:n]
            group.append([v for _,_,v in part])
            locs.append([[i,j,v["spec"],len(v["turns"])] for i,j,v in part])
        fresh.append(group)
    ks={key(r) for g in fresh for task in g for r in task}
    assert len(ks)==370 and not ks.intersection(used)
    print("fresh",len(ks),"archive",sum(len(z) for g in archives for z in g))
    for name,obj in (("inputs",dict(specs=specs,archives=archives,fresh=fresh)),("local_ids",locs)):
        (OUT/f"{name}.json").write_text(json.dumps(obj,separators=(",",":"))+"\n")


if __name__=="__main__":
    prepare()
