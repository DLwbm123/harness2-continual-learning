"""Descriptive diagnostics for the completed experiment. Not training inputs."""
from catalog import plans,HERE
from collections import Counter
import json


def audit():
    rows=list(map(json.loads,(HERE/"recorded/decisions.jsonl").read_text().splitlines()))
    train,end=rows[:9048],rows[9048:]
    tables=plans(580)
    counter=Counter()
    agreement=Counter()
    for r in end:
        v=Counter()
        for n in r["neighbours"]:
            t=train[n]
            table=tables[t["step"]]
            v.update(i for i,g in enumerate(table) if g==table[t["target"]])
        assert v[r["vote"]]==max(v.values())
        unique=list(v.values()).count(max(v.values()))==1
        counter[unique,r["target"]==r["vote"]]+=1
        for a in ("vote","hard","evidence"):
            agreement[a,r[a]==r["target"],r["frozen"]==r["target"]]+=1
    print(counter)
    print(agreement)


if __name__=="__main__":
    audit()
