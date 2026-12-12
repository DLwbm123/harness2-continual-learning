"""Read labels after process exit. Use a common month draw for each paired difference."""
from pathlib import Path
import json
import sys
import random
from collections import defaultdict

HERE=Path(__file__).resolve().parent
ARMS=("base","protect","hard","soft16","energy","shared","expert","soft","replay")
OPS=("comment","rule","effective")


def load(path):
    return list(map(json.loads,path.read_text().splitlines()))


def stats(rows,arm="soft",seed=450,reference=ARMS):
    refs=[k for k in reference if k!=arm]
    months=defaultdict(lambda:[0]*(len(refs)+1))
    for r in rows:
        group=months[r["date"][:7]]
        for i,k in enumerate(refs):
            group[i]+=int(r[arm]==r["label"])-int(r[k]==r["label"])
        group[-1]+=1
    out=dict(n=len(rows),positive=sum(r["label"] for r in rows),paired={})
    for k in reference:
        out[k]=dict(correct=sum(r[k]==r["label"] for r in rows),
                    fp=sum(r[k] and not r["label"] for r in rows),
                    fn=sum(not r[k] and r["label"] for r in rows),
                    fixed=sum(r[k]!=r["label"]==r[arm] for r in rows),
                    broken=sum(r[k]==r["label"]!=r[arm] for r in rows))
    if not rows:
        return out
    buckets=list(months.values())
    obs=[sum(t) for t in zip(*buckets)]
    rng=random.Random(seed)
    draws=[[] for k in refs]
    for _ in range(4000):
        current=[sum(t) for t in zip(*rng.choices(buckets,k=len(buckets)))]
        for i,a in enumerate(draws):
            a.append(current[i]/current[-1])
    for i,k in enumerate(refs):
        sample=sorted(draws[i])
        out["paired"][k]=[obs[i]/obs[-1],sample[99],sample[3899]]
    return out


def report(rows,meta,arm="soft",seed=450,reference=ARMS):
    assert len(rows)==meta["test"]==meta["docs"]*3
    assert len({r["id"] for r in rows})==meta["docs"]
    assert all(type(r[k]) is bool for r in rows for k in (*reference,"label"))
    def summary(g):
        return stats(g,arm,seed,reference)
    output=dict(all=summary(rows),cost=meta)
    exceptions=[]
    exact=[]
    for i in range(0,len(rows),3):
        triple=rows[i:i+3]
        assert len({r["id"] for r in triple})==1 and tuple(r["op"] for r in triple)==OPS
        a,b,c=(r["label"] for r in triple)
        if a==b or b!=c:
            exceptions.extend(triple)
        exact.append(dict(date=triple[0]["date"],label=True,**{
            k:all(r[k]==r["label"] for r in triple) for k in reference}))
    output["exceptions"]=summary(exceptions)
    output["all_three"]=summary(exact)
    output["old"]=summary([r for r in rows if r["op"]!="effective"])
    past=output["history"]={}
    trained=[k for k in reference if k!="base"]
    for op in OPS:
        block=[r for r in rows if r["op"]==op]
        output[op]=summary(block)
        past[op]={k:[sum(r[k+str(i)]==r["label"] for r in block) for i in (1,2,3)] for k in trained}
    output["retention"]={k:sum(past[op][k][2]-past[op][k][i] for i,op in enumerate(OPS[:2]))/
                           (2*meta["docs"]) for k in trained}
    output["cache_agree"]={k:sum(r[k]==r[k+"3"] for r in rows) for k in trained}
    return output


def evaluate(rows,meta):
    assert len({r["date"][:7] for r in rows})==11
    assert len(rows)==3168 and all(r["date"].startswith("2026") for r in rows)
    out=report(rows,meta)
    avg=out["all"]["paired"]
    out["passed"]=dict(primary=(avg["protect"][1]>0 and out["old"]["paired"]["protect"][1]>0
                               and out["effective"]["paired"]["protect"][1]>=-.01),
                      near_replay=avg["replay"][1]>=-.01,
                      softer=avg["hard"][1]>0,capacity=avg["soft16"][1]>0,
                      grouping=avg["energy"][1]>0,experts=avg["shared"][1]>0)
    return out


def main():
    if sys.argv[1:]==["replay"]:
        dest=HERE/"recorded"
        summary=json.loads((dest/"summary.json").read_text())
        rows=load(dest/"decisions.jsonl")
        info=summary["cost"]
        manifest=json.loads((HERE/"manifest.json").read_text())
        expected=[(r["id"],r["date"],k) for r in manifest if r["op"]=="test" for k in OPS]
        assert [(r["id"],r["date"],r["op"]) for r in rows]==expected
        out=evaluate(rows,info)
        assert out==summary
    else:
        rows=load(HERE/"decisions.jsonl")
        info=json.loads((HERE/"complete.json").read_text())
        labels=json.loads((HERE/"labels.json").read_text())
        by={r["id"]:r for r in labels}
        raw=json.loads((HERE/"inputs.json").read_text())
        expected=[(r["id"],r["date"],k) for r in raw if r["op"]=="test" for k in OPS]
        assert [(r["id"],r["date"],r["op"]) for r in rows]==expected
        assert len(by)==len(labels)==info["docs"]
        assert set(by).isdisjoint({r["id"] for r in raw if r["op"]!="test"})
        for r in rows:
            r["label"]=by[r["id"]][r["op"]]
        out=evaluate(rows,info)
        dest=HERE/"export"
        dest.mkdir(exist_ok=True)
        (dest/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
        (dest/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(out["all"]["paired"],out["passed"])


if __name__=="__main__":
    main()
