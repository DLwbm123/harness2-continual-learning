"""Canonicalize a reversible action pair and intersect compatible policies on the same clause."""
from pathlib import Path
import re
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase56" if (ROOT/"phase56").exists() else "trial56")))
from rules import LETTERS,allowed,prompt,read

ARMS=("frozen","flipped","uniform","pool","sign","both")
MATCH=re.compile(r"\b(include|exclude)\b",re.I)


def view(row,normalize):
    clause,_,_=read(row["d"],row["site"],row["notice"])
    hits=MATCH.findall(clause)
    assert sorted(x.lower() for x in hits)==["exclude","include"]
    flip=normalize and hits[0].lower()=="exclude"
    if flip:
        def swap(m):
            a=m[0]
            b="include" if a.lower()=="exclude" else "exclude"
            return b.capitalize() if a.istitle() else b
        row=dict(row,notice=MATCH.sub(swap,row["notice"]))
        if "obs" in row:
            row["obs"]=[[a,b,not y] for a,b,y in row["obs"]]
    return prompt(row,True),flip,(allowed(row) if "obs" in row else None)


def combine(texts,masks):
    by={}
    for t,m in zip(texts,masks,strict=True):
        if t not in by:
            by[t]=m
        else:
            by[t]=[x and y for x,y in zip(by[t],m,strict=True)]
        assert any(by[t])
    return [by[t] for t in texts]
