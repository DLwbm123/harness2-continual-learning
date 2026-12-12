"""All failures remain in the denominators. Both routing and generation are independently parsed."""
from pathlib import Path
import sys
import json
import importlib.util
from questions import OPS,requests,parse,one,delivery,binding,BASE,ARMS,VERSIONS

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT/("phase45" if (ROOT/"phase45").exists() else "trial45")
spec=importlib.util.spec_from_file_location("stats45",PRIOR/"analyze.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def verify(rows,table,cost):
    assert len(rows)==cost["rows"]==846
    assert len(table)==len({r["id"] for r in table})==cost["documents"]==564
    assert len({r["date"][:7] for r in table})==18
    assert all(cost["first"][k]["requests"]==len(rows) for k in VERSIONS)
    calls=dict.fromkeys(ARMS,0)
    cache={}
    targets={}
    for r,plan in zip(rows,requests(table),strict=True):
        assert all(r[k]==v for k,v in plan.items())
        assert list(r["menu"].items())==list(plan["menu"].items())
        assert r["choice"]==dict(flat=parse(r,r["calls"]["flat"]),entry=one(r,r["calls"]["entry"]))
        assert len(r["truth"])==4 and all(type(v) is bool for v in r["truth"])
        assert targets.setdefault((r["batch"],r["op"]),r["truth"])==r["truth"]
        assert set(r["runs"])==set(ARMS if r["stage"]==3 else BASE)
        for k,run in r["runs"].items():
            mode,operator,_=binding(k)
            op=r["choice"][mode]
            assert delivery(run["reply"])==run["number"]
            if op is None:
                assert all(t is None for t in run.values())
            else:
                assert op in OPS[:r["stage"]] and isinstance(run["reply"],str)
                vals=run["values"]
                assert len(vals)==4 and all(type(v) is bool for v in vals)
                assert cache.setdefault((operator,r["batch"],op),vals)==vals
                calls[k]+=1
        for a,b in (("entry","bound"),("flat","isolated")):
            assert r["runs"][a]["values"]==r["runs"][b]["values"]
    assert all(v==cost["second"][k]["requests"] for k,v in calls.items())


def correct(r,k):
    return r["runs"][k]["number"]==sum(r["truth"])


def measure(g,arms,main="bound"):
    result=old.stats(g,arm=main,seed=520,reference=arms)
    del result["positive"]
    for a in arms:
        del result[a]["fp"],result[a]["fn"]
    return result


def flags(rows,arms):
    return [dict(date=r["month"],label=True,**{a:correct(r,a) for a in arms}) for r in rows]


def stage(rows,arms):
    out=measure(flags(rows,arms),arms)
    routes=out["routes"]={}
    for name in VERSIONS:
        routes[name]=dict(valid=sum(r["choice"][name] is not None for r in rows),
            selected=sum(r["choice"][name]==r["op"] for r in rows),
            multiple=sum(r["calls"][name].count("<tool_call>")>1 for r in rows),
            matrix=[[sum(r["op"]==k and r["choice"][name]==v for r in rows)
                    for v in (*OPS,None)] for k in OPS])
    for a in arms:
        events=[(r,r["runs"][a]) for r in rows if r["runs"][a]["values"] is not None]
        assert len(events)==routes[binding(a)[0]]["valid"]
        def good(r,v):
            return sum(v["values"])==sum(r["truth"])
        s=out[a]
        s.update(tool=sum(good(r,v) for r,v in events),
                 valid=sum(v["number"] is not None for _,v in events),
                 faithful=sum(v["number"]==sum(v["values"]) for _,v in events),
                 repaired=sum(not good(r,v) and correct(r,a) for r,v in events),
                 damaged=sum(good(r,v) and not correct(r,a) for r,v in events),
                 accidental=sum(r["op"]!=r["choice"][binding(a)[0]] and correct(r,a) for r,_ in events),
                 canceled=sum(good(r,v) and r["truth"]!=v["values"] for r,v in events))
        assert s["correct"]==s["tool"]+s["repaired"]-s["damaged"]
    return out


def evaluate(rows,meta):
    parts={i:[r for r in rows if r["stage"]==i] for i in (1,2,3)}
    assert [len(v) for v in parts.values()]==[141,282,423]
    out=dict(cost=meta,steps={str(i):stage(g,ARMS if i==3 else BASE) for i,g in parts.items()})
    end=parts[3]
    out["ops"]={op:stage([r for r in end if r["op"]==op],ARMS) for op in OPS}
    first={(r["batch"],r["op"]):r for r in rows if r["stage"]==1+OPS.index(r["op"])}
    paired=[(first[r["batch"],r["op"]],r) for r in end if r["op"]!=OPS[2]]
    assert len(paired)==282
    for p,r in paired:
        assert p["form"]==r["form"] and p["code"]==r["code"] and p["ids"]==r["ids"]
        assert list(p["menu"].items())==[(k,v) for k,v in r["menu"].items() if k in p["menu"]]
    old=out["retention"]={}
    for a in BASE:
        g=[dict(date=r["month"],label=True,first=correct(p,a),final=correct(r,a)) for p,r in paired]
        block=old[a]=measure(g,("first","final"),"final")
        key=binding(a)[0]
        block["routes"]=[sum(pair[t]["choice"][key]==pair[t]["op"] for pair in paired) for t in (0,1)]
    joint=[]
    for p,r in paired:
        joint.append(dict(date=r["month"],label=True,bound=correct(r,"bound"),flat=correct(r,"flat")))
        joint.append(dict(date=r["month"],label=True,bound=not correct(p,"bound"),flat=not correct(p,"flat")))
    out["interaction"]=[2*x for x in measure(joint,("bound","flat"))["paired"]["flat"]]
    out["active"]=measure(flags(end,ARMS),ARMS,"active")["paired"]
    p=out["steps"]["3"]["paired"]
    out["passed"]=dict(primary=p["flat"][1]>0 and old["bound"]["paired"]["first"][1]>=-.01,
                       both=p["entry"][1]>0 and p["isolated"][1]>0,
                       update=p["frozen"][1]>0 and p["soft"][1]>0,interaction=out["interaction"][1]>0,
                       experts=out["active"]["pool"][1]>0)
    return out


def main():
    replay=sys.argv[1:]==["replay"]
    if replay:
        dest=HERE/"recorded"
        saved=json.loads((dest/"summary.json").read_text())
        meta=saved["cost"]
        rows=old.load(dest/"decisions.jsonl")
        table=json.loads((HERE/"manifest.json").read_text())
    else:
        meta=json.loads((HERE/"complete.json").read_text())
        rows=old.load(HERE/"decisions.jsonl")
        table=json.loads((HERE/"inputs.json").read_text())
        labels=json.loads((HERE/"labels.json").read_text())
        by={r["id"]:r for r in labels}
        assert len(by)==len(labels)==564 and set(by)=={t["id"] for t in table}
        for r in rows:
            assert "truth" not in r
            r["truth"]=[by[i][r["op"]] for i in r["ids"]]
    verify(rows,table,meta)
    out=evaluate(rows,meta)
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
