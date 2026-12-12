"""Post hoc overlap of external-memory corrections and real parameter decisions."""
from measure import ARMS,HERE
import json


def overlaps():
    rows=list(map(json.loads,(HERE/"recorded/decisions.jsonl").read_text().splitlines()))
    train,end=rows[:9048],rows[9048:]
    def right(r,a):
        return r[a]==r["target"]
    for a in ARMS:
        print(a,dict(kept=sum(not right(r,"frozen") and right(r,"vote") and right(r,a) for r in end),
                     harmed=sum(right(r,"frozen") and not right(r,a) for r in end),
                     restored=sum(right(r,"frozen") and not right(r,"vote") and right(r,a) for r in end)))
    print("pending",dict(n=sum(r["late"]==-1 for r in train),
                         early_ok=sum(r["late"]==-1 and right(r,"early") for r in train)))
    print("provisional",dict(corrected=sum(r["late"]!=-1 and right(r,"late") and not right(r,"early") for r in train),
                             lost=sum(r["late"]!=-1 and not right(r,"late") and right(r,"early") for r in train)))


if __name__=="__main__":
    overlaps()
