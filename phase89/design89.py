"""Make consultation lists from positions and scores. No actual service or field names in public traces."""
from pathlib import Path
import sys
import random
from collections import defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase78").is_dir() else "trial")+str(i))


sys.path.insert(1,str(stage(78)))
from spec78 import prompt,batches
ARMS=("long","literal","name","defined","name_low","name_mix","name_adjust",
      "low","low_adjust","random","random_adjust","mix","pooled","local")
POLICIES=("name_low","name_mix","low","random","mix")
VIEWS=("name","defined")
GROUPED={"name_mix":"name_adjust","low":"low_adjust","random":"random_adjust","mix":"local"}


def definition(spec,field,prev,now):
    key,gloss=field
    return prompt(spec,(key+" ("+gloss[:200]+")",gloss),prev,now,False)


def mixed(groups,gaps,rng,m):
    n=len(gaps)
    by=defaultdict(list)
    for j,g in enumerate(groups):
        by[g].append(j)
    assert list(by)==list(range(len(by)))
    available=m//2
    take={j:available*len(rows)//n for j,rows in by.items()}
    ranked=sorted(by,key=lambda j:-(available*len(by[j])%n))
    for key in ranked[:available-sum(take.values())]:
        take[key]+=1
    sample=set()
    for key,rows in by.items():
        sample.update(rng.sample(rows,take[key]))
    assert len(sample)==available
    extra=sorted((j for j in range(n) if j not in sample),key=lambda j:gaps[j])
    return sorted(sample.union(extra[:m-available]))


def positions(groups,a,b,step):
    n=len(groups)
    assert n==len(a)==len(b)
    m=n//5
    def low(gap):
        return sorted(sorted(range(n),key=lambda j:gap[j])[:m])
    seed=890+step*2
    return dict(name_low=low(a),name_mix=mixed(groups,a,random.Random(seed),m),low=low(b),
                random=sorted(random.Random(seed+1).sample(range(n),m)),mix=mixed(groups,b,random.Random(seed),m))
