"""Parse every free turn again, reproduce all execution and delivery metrics after model exit."""
from pathlib import Path
import importlib.util
import sys
import json
from questions import OPS,requests,parse,delivery

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT/("phase45" if (ROOT/"phase45").exists() else "trial45")
spec=importlib.util.spec_from_file_location("stats45",PRIOR/"analyze.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
ALL=("installed","frozen","shared","active","soft")
EARLY=ALL[:-1]


def verify(rows,table,cost):
    assert len(rows)==cost["rows"]==cost["first"]["requests"]==1140
    assert len(table)==len({x["id"] for x in table})==cost["documents"]==760
    assert len({r["date"][:7] for r in table})==20
    calls=0
    cache={}
    targets={}
    for r,expected in zip(rows,requests(table),strict=True):
        assert all(r[k]==v for k,v in expected.items())
        assert list(r["menu"].items())==list(expected["menu"].items())
        assert r["choice"]==parse(r,r["call"])
        assert set(r["runs"])==set(ALL if r["stage"]==3 else EARLY)
        assert len(r["truth"])==4 and all(type(y) is bool for y in r["truth"])
        assert targets.setdefault((r["batch"],r["op"]),r["truth"])==r["truth"]
        for a,v in r["runs"].items():
            assert v["number"]==delivery(v["reply"])
            if r["choice"] is None:
                assert all(t is None for t in v.values())
            else:
                assert r["choice"] in OPS[:r["stage"]] and isinstance(v["reply"],str)
                flags=v["values"]
                assert len(flags)==4 and all(type(t) is bool for t in flags)
                assert cache.setdefault((a,r["batch"],r["choice"]),flags)==flags
                calls+=1
    assert calls==cost["second"]["requests"]


def summary(rows,main,arms):
    out=old.stats(rows,arm=main,seed=510,reference=arms)
    del out["positive"]
    for k in arms:
        del out[k]["fp"],out[k]["fn"]
    return out


def correct(r,a):
    return r["runs"][a]["number"]==sum(r["truth"])


def stage(rows,arms):
    d=dict(routes=sum(r["choice"]==r["op"] for r in rows),
           valid=sum(r["choice"] is not None for r in rows),
           confusion=[[sum(r["op"]==k and r["choice"]==v for r in rows) for v in (*OPS,None)] for k in OPS])
    scores=[dict(date=r["month"],label=True,**{a:correct(r,a) for a in arms}) for r in rows]
    d.update(summary(scores,"installed",arms))
    stats=d["execution"]={}
    for a in arms:
        events=[(r,r["runs"][a]) for r in rows if r["choice"] is not None]
        def acc(r,v):
            return sum(v["values"])==sum(r["truth"])
        stats[a]=dict(tool_correct=sum(acc(r,v) for r,v in events),
                      delivered=sum(v["number"] is not None for _,v in events),
                      faithful=sum(v["number"]==sum(v["values"]) for _,v in events),
                      accidental=sum(correct(r,a) and r["choice"]!=r["op"] for r,_ in events),
                      fixed=sum(correct(r,a) and not acc(r,v) for r,v in events),
                      damaged=sum(not correct(r,a) and acc(r,v) for r,v in events),
                      canceled=sum(acc(r,v) and v["values"]!=r["truth"] for r,v in events))
        s=stats[a]
        assert d[a]["correct"]==s["tool_correct"]+s["fixed"]-s["damaged"]
    return d


def dependence(rows):
    by={(r["batch"],r["op"]):r for r in rows}
    batches=sorted({r["batch"] for r in rows})
    result={}
    for a in ALL:
        exceptions=exact=derived=n=0
        for batch in batches:
            g=[by[batch,k] for k in OPS]
            vals=[r["runs"][a]["values"] for r in g]
            if vals[1] is not None:
                n+=2
                derived+=int(4-sum(vals[1])==sum(g[0]["truth"]))+int(sum(vals[1])==sum(g[2]["truth"]))
            for i in range(4):
                truth=[r["truth"][i] for r in g]
                if truth[0]==truth[1] or truth[1]!=truth[2]:
                    exceptions+=1
                    exact+=int(all(v is not None and v[i]==t for v,t in zip(vals,truth)))
        result[a]=dict(exception_n=exceptions,exception_correct=exact,derivable=n,derived=derived,
                       direct=sum(correct(r,a) for r in rows if r["op"]!="rule"))
    return result


def evaluate(rows,cost):
    steps={k:[r for r in rows if r["stage"]==k] for k in range(1,4)}
    assert [len(g) for g in steps.values()]==[190,380,570]
    result=dict(cost=cost,steps={str(k):stage(g,ALL if k==3 else EARLY) for k,g in steps.items()})
    end=steps[3]
    result["by_operation"]={k:stage([r for r in end if r["op"]==k],ALL) for k in OPS}
    initial={(r["batch"],r["op"]):r for r in rows if r["stage"]==OPS.index(r["op"])+1}
    compared=[(initial[r["batch"],r["op"]],r) for r in end if r["op"]!=OPS[-1]]
    for p,r in compared:
        assert p["form"]==r["form"] and p["code"]==r["code"] and p["ids"]==r["ids"]
        assert list(p["menu"].items())==[(k,v) for k,v in r["menu"].items() if k in p["menu"]]
    def retention(a):
        return summary([dict(date=r["month"],label=True,first=correct(p,a),final=correct(r,a))
                        for p,r in compared],"final",("first","final"))
    result["retention"]={a:retention(a) for a in EARLY}
    result["retention_routes"]=dict(first=sum(p["choice"]==p["op"] for p,_ in compared),
                                    final=sum(r["choice"]==r["op"] for _,r in compared))
    result["date_diagnostic"]=dependence(end)
    result["active_paired"]=summary([dict(date=r["month"],label=True,**{a:correct(r,a) for a in ALL})
                                     for r in end],"active",ALL)["paired"]
    paired=result["steps"]["3"]["paired"]
    result["passed"]=dict(primary=paired["frozen"][1]>0 and paired["soft"][1]>0,
        retention=result["retention"]["installed"]["paired"]["first"][1]>=-.01,
        last_experts=paired["shared"][1]>0,
        document_experts=all(result["active_paired"][a][1]>0 for a in ("installed","shared")))
    return result


def main():
    replay=sys.argv[1:]==["replay"]
    if replay:
        dest=HERE/"recorded"
        saved=json.loads((dest/"summary.json").read_text())
        cost=saved["cost"]
        rows=old.load(dest/"decisions.jsonl")
        table=json.loads((HERE/"manifest.json").read_text())
    else:
        cost=json.loads((HERE/"complete.json").read_text())
        rows=old.load(HERE/"decisions.jsonl")
        table=json.loads((HERE/"inputs.json").read_text())
        labels=json.loads((HERE/"labels.json").read_text())
        by={r["id"]:r for r in labels}
        assert len(by)==len(labels)==760 and set(by)=={t["id"] for t in table}
        for r in rows:
            assert "truth" not in r
            r["truth"]=[by[i][r["op"]] for i in r["ids"]]
    verify(rows,table,cost)
    out=evaluate(rows,cost)
    if replay:
        assert out==saved
    else:
        dest=HERE/"export"
        dest.mkdir(exist_ok=True)
        (dest/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        (dest/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["passed"],out["steps"]["3"]["paired"])


if __name__=="__main__":
    main()
