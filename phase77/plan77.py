"""No decision in a batch needs the current receipts or hidden intent."""
from pathlib import Path
import math
import random
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORLDS=("bank","domain","moving")
ADAPT=("reuse","unpenalized","miss","paired")
ARMS=("long","short","fixed","random",*ADAPT)
RATES=(0,1,2,3,4)  # Units of one twentieth per batch.


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase58").is_dir() else "trial")+str(i))


def score(q,win,loss,miss,n,arm):
    if not q:
        return 0.
    if arm=="miss":
        win,loss=miss,0
    raw=win-loss-.01*n
    if arm!="unpenalized":
        raw-=2*(1+win+loss)**.5
    return raw


def measure(parts):
    # One fold is kept separate until its own sorted prefixes have been counted.
    out=[]
    for q in RATES:
        n=win=loss=miss=0
        for f in parts:
            m=len(f)*q//20
            n+=m
            for good_long,good_short in f[:m]:
                win+=int(good_long and not good_short)
                loss+=int(good_short and not good_long)
                miss+=int(not good_short)
        out.append(dict(q=q,n=n,win=win,loss=loss,miss=miss))
    return out


def policy(stats):
    budget={}
    for a in ADAPT:
        values=stats["inside" if a=="reuse" else "held"]
        assert [v["q"] for v in values]==list(RATES)
        budget[a]=max(RATES,key=lambda q:score(**values[q],arm=a))
    return budget


def groups(gaps,budget,rng):
    assert all(math.isfinite(x) and x>=0. for x in gaps)
    size=len(gaps)
    rank=sorted(range(size),key=lambda j:gaps[j])
    selected={k:sorted(rank[:size*q//20]) for k,q in dict(fixed=4,**budget).items()}
    selected["random"]=sorted(rng.sample(range(size),len(selected["paired"])))
    return selected
