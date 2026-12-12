"""Paired, stratified resampling of intact workspaces, with identical draws for contrasts."""
import json
import sys
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
from operator import itemgetter
from functools import lru_cache

@lru_cache(None)
def draws(sizes,seed):
    rng=Random(seed)
    out=[]
    for _ in range(4000):
        left=0
        sample=[]
        for n in sizes:
            sample.extend(rng.choices(range(left,left+n),k=n))
            left+=n
        out.append(itemgetter(*sample))
    return out


def interval(values,seed):
    # values[stratum][cluster] contains [numerator,denominator] counts
    sizes=tuple(len(g) for g in values.values())
    flat=[pair for g in values.values() for pair in g.values()]
    a,b=zip(*flat)
    assert min(b)>0 and len(a)>=2
    runs=draws(sizes,seed)
    if min(b)==max(b):
        den=sum(b)
        obs=sorted(sum(f(a))/den for f in runs)
    else:
        obs=sorted(sum(f(a))/sum(f(b)) for f in runs)
    return [sum(a)/sum(b),obs[99],obs[3899]]


def compare(table,left,right,seed):
    groups=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for r in table:
        x=groups[r["stratum"]][r["site"]]
        x[0]+=int(r[left])-int(r[right])
        x[1]+=1
    return interval(groups,seed)


def stats(rows,arms,contrasts,seed):
    assert rows
    return dict(n=len(rows),correct={a:sum(r[a] for r in rows) for a in arms},
                diff={a+"-"+b:compare(rows,a,b,seed) for a,b in contrasts})


def save_or_check(folder,fn):
    replay=sys.argv[1:]==["replay"]
    assert replay or len(sys.argv)==1
    root=folder/"recorded"
    if replay:
        old=json.loads((root/"summary.json").read_text())
        raw=root
        cost=old["cost"]
    else:
        raw=folder.parent/"runs"/folder.name
        cost=json.loads((raw/"complete.json").read_text())
    rows=list(map(json.loads,(raw/"decisions.jsonl").read_text().splitlines()))
    summary=fn(rows,cost)
    summary["cost"]=cost
    if replay:
        assert old==json.loads(json.dumps(summary))
    else:
        root.mkdir(exist_ok=True)
        (root/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
        (root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("replay" if replay else "scored",summary.get("passed"),len(rows))
