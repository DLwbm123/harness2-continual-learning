"""Descriptive diagnostic after scoring. Relate first acceptance to the available table histories."""
from pathlib import Path
from collections import Counter
import sys
import json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"phase58"))
from catalog import plans


def coverage():
    rows=list(map(json.loads,(here/"recorded/decisions.jsonl").read_text().splitlines()))[:9048]
    tables=plans(580)
    for t in range(2,7):
        def key(i):
            return tuple(s[i] for s in tables[:t+1])
        freq=Counter(key(i) for i in range(77))
        determined={i for i in range(77) if freq[key(i)]==1}
        earned={r["edits"][t-r["step"]] for r in rows if r["step"]<=t}-{-1}
        held=[r for r in rows if r["step"]==t+1]
        print(dict(versions=t+1,single=len(determined),active=len(earned),outside=len(earned-determined),
                   next_n=len(held),uncovered=sum(r["target"] not in earned for r in held),
                   outputs={a:len(set(r[a] for r in held)) for a in ("fixed","residual")}))
    print("outcomes",Counter((r["latest"]==r["target"],r["early"]==r["target"]) for r in rows))


if __name__=="__main__":
    coverage()
