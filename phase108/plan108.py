"""Immutable budgets and order generation for dense learning curves."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import stage,N,D,G,K,mix,rotate,storage
sys.path.extend(str(stage(i)) for i in (104,106,107,102))
SEEDS=tuple(range(1080,1090))
STEP=8
POINTS=tuple(range(0,129,STEP))
B=len(POINTS)-1
ARMS=("last16","local","fixed","short","mixed","one")


def spread(block):
    # Reorder BEFORE exposing any outcomes. Exactly floor(n/5) calls in every prefix.
    ids=block["ids"]
    selected=set(block["priority"][:len(ids)//5])
    yes=iter(i for i,q in enumerate(ids) if q in selected)
    no=iter(i for i,q in enumerate(ids) if q not in selected)
    order=[next(yes if (j+1)%5==0 else no) for j in range(len(ids))]
    rows=[ids[i] for i in order]
    assert len(set(rows))==len(ids) and set(rows[4::5])==selected
    return dict(ids=rows,receipts=[block["receipts"][i] for i in order],
                priority=block["priority"],table=block["table"])


def prefixes(block):
    for n in range(STEP,len(block["ids"])+1,STEP):
        rows=block["ids"][:n]
        positions=set(rows)
        order=[i for i in block["priority"] if i in positions]
        assert set(order[:n//5])==set(rows[4::5])
        yield dict(ids=rows,priority=order,table=block["table"],receipts=block["receipts"][:n]),n==len(block["ids"])
