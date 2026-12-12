"""Compare final actual tokens and cached learning curves in paired whole months."""
from pathlib import Path
from collections import defaultdict,Counter
import random
import json
import sys

HERE=Path(__file__).resolve().parent
OPS=("comment","rule","effective")
ARMS=("base","last","increment","pca","shared","expert","protect","replay")


def boot(rows,refs,seed):
    if not rows:
        return {}
    groups=defaultdict(lambda:[0]*(len(refs)+1))
    for r in rows:
        values=groups[r["date"][:7]]
        for i,a in enumerate(refs):
            values[i]+=int(r["protect"]==r["label"])-int(r[a]==r["label"])
        values[-1]+=1
    months=list(groups.values())
    rng=random.Random(seed)
    boot=[[] for a in refs]
    obs=[sum(v) for v in zip(*months)]
    for _ in range(4000):
        draw=rng.choices(months,k=len(months))
        counts=[sum(v) for v in zip(*draw)]
        for i in range(len(refs)):
            boot[i].append(counts[i]/counts[-1])
    return {a:[obs[i]/obs[-1],v[99],v[3899]] for i,(a,v) in
            enumerate(zip(refs,map(sorted,boot),strict=True))}


def summarize(rows):
    sub=dict(n=len(rows),positive=sum(x["label"] for x in rows))
    for k in ARMS:
        correct=sum(r[k]==r["label"] for r in rows)
        sub[k]=dict(correct=correct,fp=sum(r[k] and not r["label"] for r in rows),
                    fn=sum(not r[k] and r["label"] for r in rows),
                    fixed=sum(r[k]!=r["label"]==r["protect"] for r in rows),
                    broken=sum(r[k]==r["label"]!=r["protect"] for r in rows))
    sub["paired"]=boot(rows,[k for k in ARMS if k!="protect"],430)
    return sub


def report(rows,weak,meta):
    assert len(rows)==meta["test"]==meta["docs"]*3
    combined=dict(cost=meta,all=summarize(rows))
    assert len({r["id"] for r in rows})==meta["docs"]
    assert all(type(r[a]) is bool for r in rows for a in (*ARMS,"label"))
    exact=[]
    uncommon=[]
    for i in range(0,len(rows),3):
        batch=rows[i:i+3]
        assert len({r["id"] for r in batch})==1 and tuple(r["op"] for r in batch)==OPS
        comment,rule,effective=(r["label"] for r in batch)
        if comment==rule or rule!=effective:
            uncommon+=batch
        exact.append(dict(date=batch[0]["date"],label=True,
                          **{a:all(r[a]==r["label"] for r in batch) for a in ARMS}))
    combined["all_three"]=summarize(exact)
    combined["exceptions"]=summarize(uncommon)
    combined["old"]=summarize([r for r in rows if r["op"]!="effective"])
    history={}
    weak_check={}
    for op in OPS:
        group=[r for r in rows if r["op"]==op]
        assert len(group)==meta["docs"]
        combined[op]=summarize(group)
        history[op]={k:[sum(r[k+str(step)]==r["label"] for r in group) for step in (1,2,3)]
                     for k in ARMS[1:]}
        use=[x for x in weak if x["op"]==op]
        available=[x for x in use if x["teacher"] is not None]
        assert len(available)==meta["stages"][op]["n"]
        weak_check[op]=dict(total=len(use),used=len(available),correct=sum(
            r["teacher"]==r["label"] for r in available))
    combined["history"]=history
    combined["retention"]={a:sum(history[k][a][2]-history[k][a][i] for i,k in enumerate(OPS[:2]))/
                            (2*meta["docs"]) for a in ARMS[1:]}
    combined["weak"]=weak_check
    combined["cache_agree"]={k:sum(r[k]==r[k+"3"] for r in rows) for k in ARMS[1:]}
    avg=combined["all"]["paired"]
    combined["passed"]=dict(primary=(avg["base"][1]>0 and avg["increment"][1]>0
                                   and combined["effective"]["paired"]["increment"][1]>=-.01),
                            grouping=avg["pca"][1]>0,experts=avg["shared"][1]>0)
    return combined


def records(path):
    return list(map(json.loads,path.read_text().splitlines()))


def main():
    if sys.argv[1:]==["replay"]:
        dest=HERE/"recorded"
        summary=json.loads((dest/"summary.json").read_text())
        output=report(records(dest/"decisions.jsonl"),records(dest/"weak.jsonl"),summary["cost"])
        assert output==summary
    else:
        rows=records(HERE/"decisions.jsonl")
        raw=json.loads((HERE/"inputs.json").read_text())
        keys=json.loads((HERE/"labels.json").read_text())
        labels={x["id"]:x for x in keys}
        assert len(keys)==len(labels) and set(labels)=={x["id"] for x in raw if x["op"]!="rule"}
        meta=json.loads((HERE/"complete.json").read_text())
        expected=[(r["date"],r["id"],k) for r in raw if r["op"]=="test" for k in OPS]
        assert [(r["date"],r["id"],r["op"]) for r in rows]==expected
        for r in rows:
            r["label"]=labels[r["id"]][r["op"]]
        weak=[dict(id=x["id"],op=x["op"],teacher=x["teacher"],label=labels[x["id"]][x["op"]])
              for x in raw if x["op"] in ("comment","effective")]
        prior=HERE.parent/("phase41/recorded" if (HERE.parent/"phase41").exists() else "trial41/export")
        old=records(prior/"weak.jsonl")
        assert {x["id"]:x["teacher"] for x in old if x["teacher"] is not None}=={
            x["id"]:x["teacher"] for x in raw if x["op"]=="rule"}
        weak.extend(dict(id=r["id"],op="rule",teacher=r["teacher"],label=r["label"]) for r in old)
        assert {x["id"] for x in weak}.isdisjoint({x["id"] for x in rows})
        output=report(rows,weak,meta)
        dest=HERE/"export"
        dest.mkdir(exist_ok=True)
        (dest/"summary.json").write_text(json.dumps(output,indent=2)+"\n")
        for name,items in (("weak",weak),("decisions",rows)):
            (dest/(name+".jsonl")).write_text("".join(json.dumps(r)+"\n" for r in items))
    print(output["weak"])
    print("total",output["all"]["n"],{a:output["all"][a]["correct"] for a in ARMS})
    print("effects",output["all"]["paired"],output["passed"])


if __name__=="__main__":
    main()
