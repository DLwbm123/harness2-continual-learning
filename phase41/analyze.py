"""Post-exit chronological audit. No summaries or free-text action strings in exports."""
from collections import defaultdict
from pathlib import Path
import random
import json
from statistics import mean

HERE=Path(__file__).resolve().parent
ARMS=("base","memory","adam","shared","expert","joint")


def measure(rows,arm):
    months=defaultdict(list)
    for r in rows:
        months[r["date"][:7]].append(r)
    fp=fn=exact=final=0
    errors=[]
    for group in months.values():
        delta=0
        for r in group:
            y,z=r["label"],r[arm]
            fp+=int(not y and z)
            fn+=int(y and not z)
            delta+=int(z)-int(y)
            exact+=int(delta==0)
        errors.append(abs(delta))
        final+=int(delta==0)
    return dict(n=len(rows),correct=len(rows)-fp-fn,fp=fp,fn=fn,
                running=exact,months=len(months),exact_final=final,mae=mean(errors))


def interval(rows,ref):
    strata=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for r in rows:
        item=strata[r["date"][:4]][r["date"][:7]]
        item[0]+=int(r["joint"]==r["label"])-int(r[ref]==r["label"])
        item[1]+=1
    rg=random.Random(410)
    groups=[list(months.values()) for months in strata.values()]
    def score(s):
        return sum(d for d,n in s)/sum(n for d,n in s)
    boot=sorted(score([p for g in groups for p in rg.choices(g,k=len(g))]) for _ in range(4000))
    return [score([p for g in groups for p in g]),boot[99],boot[3899]]


def stats(rows,meta,weak):
    future=[r for r in rows if r["split"]=="future"]
    report={"cost":meta,"weak":weak,"future":{arm:measure(future,arm) for arm in ARMS}}
    for y in range(2019,2024):
        sub=[r for r in rows if r["date"].startswith(str(y))]
        report[str(y)]={arm:measure(sub,arm) for arm in ARMS}
        if y<=2021:
            report[str(y)]["history"]={k:[sum(r[k+str(step)]==r["label"] for r in sub)
                                          for step in (2019,2020,2021)]
                                        for k in ARMS[2:]}
    report["paired"]={k:interval(future,k) for k in ARMS[:-1]}
    report["passed"]=all(report["paired"][k][1]>0 for k in ("base","adam"))
    report["cache_agree"]={k:sum(r[k]==r[k+"2021"] for r in rows) for k in ARMS[2:]}
    report["transitions"]={k:{"fixed":sum(r[k]!=r["label"]==r["joint"] for r in future),
                               "broken":sum(r[k]==r["label"]!=r["joint"] for r in future)}
                           for k in ARMS[:-1]}
    return report


def main():
    meta=json.loads((HERE/"complete.json").read_text())
    inputs=json.loads((HERE/"inputs.json").read_text())
    labels={x["id"]:x["label"] for x in json.loads((HERE/"labels.json").read_text())}
    rows=list(map(json.loads,(HERE/"decisions.jsonl").read_text().splitlines()))
    assert len(rows)==meta["test"]
    assert len(inputs)==len(labels) and {x["id"] for x in inputs}==set(labels)
    for x,item in zip(rows,(x for x in inputs if x["split"]!="learn"),strict=True):
        assert all(x[k]==item[k] for k in ("id","split","date"))
        assert item["teacher"] is None and all(type(x[a]) is bool for a in ARMS)
        x["label"]=labels[x["id"]]
    weak=[]
    for x in inputs:
        if x["split"]=="learn":
            weak.append(dict(id=x["id"],date=x["date"],teacher=x["teacher"],label=labels[x["id"]]))
    usable=[r for r in weak if r["teacher"] is not None]
    assert len(usable)==meta["source"]
    audit=dict(total=len(weak),usable=len(usable),correct=sum(r["teacher"]==r["label"] for r in usable))
    report=stats(rows,meta,audit)
    export=HERE/"export"
    export.mkdir(exist_ok=True)
    (export/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    for file,items in (("decisions",rows),("weak",weak)):
        (export/(file+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in items))
    print(report["future"],report["paired"])


if __name__=="__main__":
    main()
