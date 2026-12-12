"""Whole-stream bootstrap and descriptive forecasts. A switch has class index 0."""
from collections import defaultdict
import math
import random


def metrics(rows,arm):
    d=[r[arm] for r in rows]
    y=[r["answer"] for r in rows]
    n=len(d)
    result=dict(n=n,correct=sum((v>0)==(a==0) for v,a in zip(d,y)),switch=sum(v>0 for v in d),
                false_switch=sum(v>0 and a==1 for v,a in zip(d,y)),missed=sum(v<=0 and a==0 for v,a in zip(d,y)))
    if arm not in ("vote","keep","always"):
        result["ce"]=sum(math.log1p(math.exp(v if a else -v)) for v,a in zip(d,y))/n
    return result


def paired(rows,a,b,seed=360):
    grouped=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for r in rows:
        v=grouped[r["kind"]][r["seed"]]
        v[0] += int((r[a]>0)==(r["answer"]==0))-int((r[b]>0)==(r["answer"]==0))
        v[1] += 1
    groups=[list(k.values()) for k in grouped.values()]
    def delta(sample):
        return sum(p for p,n in sample)/sum(n for p,n in sample)
    rng=random.Random(seed)
    values=sorted(delta([v for group in groups for v in rng.choices(group,k=len(group))]) for _ in range(4000))
    return [delta([v for group in groups for v in group]),values[99],values[3899]]
