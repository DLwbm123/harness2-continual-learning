"""Offline public replay. Check the disjoint manifest and recover the paired intervals."""
import json
from collections import Counter
from analyze import HERE,ARMS,stats


def main():
    root=HERE/"recorded"
    rows=list(map(json.loads,(root/"decisions.jsonl").read_text().splitlines()))
    weak=list(map(json.loads,(root/"weak.jsonl").read_text().splitlines()))
    index=json.loads((HERE/"manifest.json").read_text())
    assert len(index)==len({r["id"] for r in index})==len(rows)+len(weak)
    for x,r in zip((x for x in index if x["split"]=="learn"),weak,strict=True):
        assert (r["id"],r["date"])==(x["id"],x["date"])
        assert r["date"][:4]<"2022" and (r["teacher"] is None or type(r["teacher"]) is bool)
    for x,r in zip((x for x in index if x["split"]!="learn"),rows,strict=True):
        assert x=={k:r[k] for k in ("id","date","split")}
        assert (r["split"]=="future")==(r["date"][:4]>="2022")
        assert all(type(r[a]) is bool for a in (*ARMS,"label")) and "teacher" not in r
    use=[r for r in weak if r["teacher"] is not None]
    audit=dict(total=len(weak),usable=len(use),correct=sum(r["teacher"]==r["label"] for r in use))
    saved=json.loads((root/"summary.json").read_text())
    assert len(use)==saved["cost"]["source"] and len(rows)==saved["cost"]["test"]
    result=stats(rows,saved["cost"],audit)
    assert result==saved
    print(Counter(x["split"] for x in index),audit)
    print("Future",result["future"])
    print("Joint differences",result["paired"],"passed",result["passed"])


if __name__=="__main__":
    main()
