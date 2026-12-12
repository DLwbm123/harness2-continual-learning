from pathlib import Path
import sys
from dataclasses import replace
from random import Random
from collections import defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def folder(i):
    return ROOT/(("phase" if (ROOT/"phase53").exists() else "trial")+str(i))
sys.path.insert(0,str(folder(53)))
from stream import history,evaluation

ARMS=("frozen","ordinary","shuffled","paired")
FORMS=("plain","rewrite")


def mark(row,key):
    return replace(row,site=key+row.site,other=key+row.other,uid=key+row.uid)


def train():
    return [mark(r,"K") for r,_ in history(540)]


def test():
    return [mark(r,"K") for r in evaluation(540,64)]


def pairs(rows,seed):
    perm=list(range(len(rows)))
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r.domain,r.target(0),r.target(1)].append(i)
    rng=Random(seed)
    for g in groups.values():
        v=g.copy()
        rng.shuffle(v)
        for i,j in zip(g,v):
            perm[i]=j
    assert sorted(perm)==list(range(len(rows)))
    return perm
