"""Allow historical target candidates from multiple earlier receipt tables, never for fast routing."""
from pathlib import Path
from collections import Counter
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase90").is_dir() else "trial")+str(i))


sys.path.insert(1,str(stage(90)))
from rules90 import K,N,partial,scope
SEEDS=(910,911,912)
WAYS=("pooled","once","renew")
ARMS=("frozen","original","safe","open","initial","shared","near",*WAYS)


def widen(trusted,groups):
    assert groups and all(len(q)==K and sum(q)>=8 for q in groups)
    hits=Counter(c for q in groups for c in scope(q))
    pooled=scope([sum(xs) for xs in zip(*groups,strict=True)])
    return {a:sorted(set(b)|set(trusted)) for a,b in (
        ("pooled",pooled),("once",hits),("renew",[i for i,v in hits.items() if v>=2]))}
