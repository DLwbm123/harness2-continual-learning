"""This file contains chronology only. There is no outcome data on the model side."""
import random
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def stage(i):
    return ROOT/(("phase" if (ROOT/"phase64").is_dir() else "trial")+str(i))

SEEDS=tuple(range(680,688))
POLICIES=("all","random","margin","global","residual","projected")
ABLATE=("anchor","hard","fixed")
ARMS=(*POLICIES,*ABLATE)


def sequence(seed,n=9048):
    order=list(range(n))
    random.Random(seed+10000).shuffle(order)
    return [order[n*t//7:n*(t+1)//7] for t in range(7)]


def budget(n,t,a):
    return n if not t or a=="all" else n//5


def draw(n,t,seed):
    return sorted(random.Random(100*seed+t).sample(range(n),budget(n,t,"random")))
