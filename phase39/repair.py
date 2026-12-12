"""Decode the recorded frozen token index from a1a2cd8. No target or model access."""
import json
from pathlib import Path
import sys


def decode(rows):
    n=0
    for old in rows:
        # true was option 0, false option 1. bool(index) inverted the answer.
        r=old.copy()
        assert type(old["base"]) is bool
        r["base"]=not old["base"]
        for i in (1,2,3):
            if not old[f"matched{i}"]:
                assert old[f"dictionary{i}"]==old["base"]
                r[f"dictionary{i}"]=r["base"]
        assert all(r[k]==v for k,v in old.items() if k!="base" and not k.startswith("dictionary"))
        n+=1
        yield r
    assert n==3456


if __name__=="__main__":
    original,corrected=map(Path,sys.argv[1:])
    with original.open() as src,corrected.open("x") as dst:
        for record in decode(map(json.loads,src)):
            dst.write(json.dumps(record)+"\n")
