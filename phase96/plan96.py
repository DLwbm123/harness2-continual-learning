"""Select a fixed number of teaching examples. The recipient never sees proposer scores."""
from pathlib import Path
import random
import sys
import math
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase94" if (ROOT/"phase94").is_dir() else "trial94")))
from plan94 import ARMS as HISTORY,FEW,SEEDS,SIZE,WORLDS,stream,world,stage,Thresholds,deliver

ARMS=("early","fresh","previous","instant","own","assigned","flip","random")
MAIN=ARMS[:2]
HISTORIES=dict(own="low",fresh="both",instant="current")


def lowest(gaps):
    assert all(math.isfinite(x) and x>=0 for x in gaps)
    return sorted(sorted(range(len(gaps)),key=gaps.__getitem__)[:len(gaps)//5])


def propose(seed,t,own,hints):
    assert 2<=t<=5
    n=len(own)
    early,fresh,previous,instant,top,last,purchased=zip(*hints,strict=True)
    order=sorted(range(n),key=lambda j:(top[j]==last[j],fresh[j]))
    sample=random.Random(50000+1000*seed+t).sample(range(n),n//5)
    picks=dict(early=lowest(early),fresh=lowest(fresh),previous=lowest(previous),
               instant=lowest(instant),own=lowest(own),assigned=[i for i,z in enumerate(purchased) if z],
               flip=sorted(order[:n//5]),random=sorted(sample))
    assert all(len(set(index))==n//5 for index in picks.values())
    if t in (2,3):
        assert picks["fresh"]==picks["instant"]
    if t==2:
        assert picks["early"]==picks["previous"]
    return picks


def chosen(raw,arm):
    j=ARMS.index(arm)
    return [i for i,r in enumerate(raw) if r[5][j] is not None]
