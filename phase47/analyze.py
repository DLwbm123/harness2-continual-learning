"""Evaluate independent documents after inference, preserving all six answers in month blocks."""
from pathlib import Path
from collections import Counter
import importlib.util
import json
import sys
from prompts import OPS,test_plan

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT/("phase45" if (ROOT/"phase45").exists() else "trial45")
spec=importlib.util.spec_from_file_location("stats45",PRIOR/"analyze.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
ARMS=("base","protect","soft","unpaired","shared","lexical","known","pair")
LEARNED=("unpaired","shared","pair")
ROUTED=LEARNED+("lexical","known")


def measure(g):
    return old.stats(g,arm="pair",seed=470,reference=ARMS)


def route(rows):
    groups={}
    for arm in ROUTED:
        choice=arm+"_choice"
        assert all(r[choice] in (0,1,2) for r in rows)
        matched=[r for r in rows if r[choice]==OPS.index(r["op"])]
        groups[arm]=dict(correct=len(matched),n=len(rows),
            matched_disagree=sum(r[arm]!=r["known"] for r in matched),
            off_route_count=sum(r[choice]!=OPS.index(r["op"]) and r[arm]==r["label"] for r in rows),
            confusion=[[sum(r["op"]==k and r[choice]==j for r in rows) for j in range(3)] for k in OPS])
    return groups


def report(rows,meta):
    assert len(rows)==meta["test"]==4398 and len({r["id"] for r in rows})==meta["docs"]==733
    assert all(type(r[k]) is bool for r in rows for k in (*ARMS,"label"))
    assert all(OPS[r["known_choice"]]==r["op"] for r in rows)
    assert len(set(r["date"][:7] for r in rows))==12
    out=dict(cost=meta,all=measure(rows),routes=route(rows))
    out["old"]=measure([r for r in rows if r["op"]!="effective"])
    for k in OPS:
        out[k]=measure([r for r in rows if r["op"]==k])
    triples=[]
    for i in range(0,len(rows),3):
        part=rows[i:i+3]
        assert tuple(r["op"] for r in part)==OPS and len({(r["id"],r["style"]) for r in part})==1
        triples.append(dict(id=part[0]["id"],date=part[0]["date"],style=part[0]["style"],label=True,
            **{k:all(r[k]==r["label"] for r in part) for k in ARMS}))
    out["all_three"]=measure(triples)
    for style in ("original","novel"):
        g=[r for r in rows if r["style"]==style]
        assert len(g)==2199
        o=out[style]=measure(g)
        o["routes"]=route(g)
        o["all_three"]=measure([x for x in triples if x["style"]==style])
        o["tasks"]={k:measure([r for r in g if r["op"]==k]) for k in OPS}
    history={}
    for k in OPS:
        g=[r for r in rows if r["op"]==k]
        history[k]={a:[sum(r[a+str(i)]==r["label"] for r in g) for i in range(1,4)] for a in LEARNED}
    out["history"]=history
    out["retention"]={a:sum(history[k][a][2]-history[k][a][i] for i,k in enumerate(OPS[:2]))/
                        (4*meta["docs"]) for a in LEARNED}
    out["cache_agree"]={k:sum(r[k]==r[k+"3"] for r in rows) for k in LEARNED}
    out["cache_route_agree"]={k:sum(r[k+"_choice"]==r[k+"3_choice"] for r in rows) for k in LEARNED}
    a=out["all"]["paired"]
    out["passed"]=dict(primary=(a["protect"][1]>0 and a["soft"][1]>0 and
                       out["effective"]["paired"]["protect"][1]>=-.01 and
                       out["old"]["paired"]["soft"][1]>=-.01),
                       novel=out["novel"]["paired"]["soft"][1]>0,paired=a["unpaired"][1]>0,
                       lexical=a["lexical"][1]>0,experts=a["shared"][1]>0)
    return out


def main():
    if sys.argv[1:]==["replay"]:
        dest=HERE/"recorded"
        rows=old.load(dest/"decisions.jsonl")
        table=json.loads((HERE/"manifest.json").read_text())
        saved=json.loads((dest/"summary.json").read_text())
        meta=saved["cost"]
    else:
        rows=old.load(HERE/"decisions.jsonl")
        meta=json.loads((HERE/"complete.json").read_text())
        table=json.loads((HERE/"inputs.json").read_text())
        labels=json.loads((HERE/"labels.json").read_text())
        by={x["id"]:x for x in labels}
        assert len(labels)==len(by)==733
        assert set(by).isdisjoint({x["id"] for x in table if x["op"]!="test"})
        for r in rows:
            r["label"]=by[r["id"]][r["op"]]
    plan=test_plan([x for x in table if x["op"]=="test"])
    for r,(t,k,s,f) in zip(rows,plan,strict=True):
        assert (r["id"],r["date"],r["op"],r["style"],r["form"])==(t["id"],t["date"],k,s,f)
    out=report(rows,meta)
    if sys.argv[1:]==["replay"]:
        assert out==saved
    else:
        dest=HERE/"export"
        dest.mkdir(exist_ok=True)
        (dest/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        (dest/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["all"]["paired"],out["passed"])


if __name__=="__main__":
    main()
