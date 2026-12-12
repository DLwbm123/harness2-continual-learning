"""Measure reliance on a single type decision. No references enter the inference program."""
from pathlib import Path
import sys
import json
from collections import Counter,defaultdict

ROOT=Path(__file__).resolve().parent.parent
OPS=("comment","rule","effective")


def linked(x):
    return not x[1],x[1],x[1]


def observations(rows):
    per_doc=defaultdict(dict)
    fields=None
    for r in rows:
        if fields is None:
            fields=["truth",*r["values"]]
        assert set(fields)==set(r["values"])|{"truth"}
        for i,idx in enumerate(r["ids"]):
            assert r["op"] not in per_doc[idx]
            d={k:v[i] for k,v in r["values"].items()}
            per_doc[idx][r["op"]]=dict(d,truth=r["truth"][i])
    assert len(per_doc)*3==len(rows)*4
    assert all(set(v)==set(OPS) for v in per_doc.values())
    return {doc:{k:tuple(row[op][k] for op in OPS) for k in fields}
            for doc,row in per_doc.items()}


def details(rows,docs,name):
    stats={}
    for group in ("all","typical","exception"):
        kept=[r for r in docs.values() if group=="all" or
              ((r["truth"]==linked(r["truth"]))==(group=="typical"))]
        t=stats[group]=dict(n=len(kept))
        t["matches_type_pattern"]=sum(r[name]==linked(r[name]) for r in kept)
        t["all_three"]=sum(r[name]==r["truth"] for r in kept)
        t["correct"]=[sum(r[name][i]==r["truth"][i] for r in kept) for i in range(3)]
        t["type_only_correct"]=[sum(linked(r[name])[i]==r["truth"][i] for r in kept) for i in range(3)]
    dates=[r for r in rows if r["op"]!="rule"]
    stats["date_reports"]=dict(n=len(dates),
        delivered=sum(sum(r["truth"])==r["delivered"][name] for r in dates),
        derived_from_type=sum(sum(r["truth"])==sum(linked(docs[x][name])[OPS.index(r["op"])]
                                                    for x in r["ids"]) for r in dates))
    for j in (0,2):
        conflict=[r for r in docs.values() if r["truth"][j]!=linked(r["truth"])[j]]
        stats["exception_"+OPS[j]]=dict(n=len(conflict),
            date_correct=sum(r[name][j]==r["truth"][j] for r in conflict),
            date_and_type_correct=sum(r[name][j]==r["truth"][j] and
                                      r[name][1]==r["truth"][1] for r in conflict))
    return stats


def report(phase):
    assert phase in ("48","50","52")
    root=ROOT/("phase"+phase)/"recorded"
    rows=list(map(json.loads,(root/"decisions.jsonl").read_text().splitlines()))
    if phase=="52":
        # All single-entry answers in the final stage agreed with their executed sum.
        rows=[r for r in rows if r["stage"]==3]
        names=("bound","shared","pool","active","soft","frozen")
        for r in rows:
            assert r["choice"]["entry"]==r["op"]
            r["values"]={a:r["runs"][a]["values"] for a in names}
            r["delivered"]={a:r["runs"][a]["number"] for a in names}
            assert all(r["delivered"][a]==sum(r["values"][a]) for a in names)
    docs=observations(rows)
    manifest=json.loads((root.parent/"manifest.json").read_text())
    assert set(docs)=={x["id"] for x in manifest}
    counts=Counter("".join(str(int(v)) for v in r["truth"]) for r in docs.values())
    return dict(patterns=dict(sorted(counts.items())),
                arms={a:details(rows,docs,a) for a in rows[0]["values"]})


if __name__=="__main__":
    print(json.dumps({p:report(p) for p in sys.argv[1:]},indent=2))
