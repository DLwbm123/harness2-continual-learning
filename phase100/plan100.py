"""Observed agreement is available at writing time. No reference answers enter the split."""
from pathlib import Path
import sys
import random
import json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase94" if (ROOT/"phase94").is_dir() else "trial94")))
from plan94 import stage,world,stream,WORLDS,SEEDS
ARMS=("base","agree","differ","all","equal_agree","equal_differ")


def split(seed,t,rows):
    bought=[i for i,r in enumerate(rows) if r[1] is not None]
    kept=[i for i in bought if rows[i][4]]
    agree=[i for i in bought if not rows[i][4] and rows[i][0]==rows[i][1]]
    differ=[i for i in bought if not rows[i][4] and rows[i][0]!=rows[i][1]]
    assert sorted(kept+agree+differ)==bought and len(bought)==len(rows)//5
    m=min(len(agree),len(differ))
    for g,ids in enumerate((agree,differ)):
        random.Random(100000+100*seed+2*t+g).shuffle(ids)
    sets=dict(base=kept,agree=sorted(kept+agree),differ=sorted(kept+differ),all=bought,
              equal_agree=sorted(kept+agree[:m]),equal_differ=sorted(kept+differ[:m]))
    meta=dict(base=len(kept),agree=len(agree),differ=len(differ),total=len(bought),matched=m)
    return sets,meta


def recorded(path):
    with path.open() as f:
        for row in f:
            yield json.loads(row)
