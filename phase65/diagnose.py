"""Post-scoring checks. No eligibility decision in the trial uses true exposure or intent."""
from pathlib import Path
from collections import Counter
import json
from itertools import groupby


def audit():
    rows=list(map(json.loads,(Path(__file__).resolve().parent/"recorded"/"decisions.jsonl").read_text().splitlines()))[:9048]
    encountered=set()
    counts=Counter()
    predicted=Counter()
    for t,stream in groupby(rows,key=lambda r:r["step"]):
        batch=list(stream)
        current={r["target"] for r in batch}
        if 1<=t<7:
            assert encountered.isdisjoint(current)
            for r in batch:
                y=r["target"]
                counts["n"]+=1
                for a in ("frozen","anchor","mutual","full","adaptive","median"):
                    counts[a+"_old"]+=r[a] in encountered
                    counts[a+"_fine"]+=r[a]==y
                for a in ("adaptive","median"):
                    if r[a+"_use"]:
                        counts[a+"_uses"]+=1
                        counts[a+"_win"]+=r[a]==y!=r["frozen"]
                        counts[a+"_loss"]+=r["frozen"]==y!=r[a]
        if t:
            for r in batch:
                for k,a in enumerate(("anchor","full","mutual")):
                    predicted[(t<7,a)]+=r["changes"][0][k]==r["target"]
        encountered|=current
    print(dict(counts))
    print(predicted)


if __name__=="__main__":
    audit()
