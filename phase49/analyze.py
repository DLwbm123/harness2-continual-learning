"""Post-exit reconstruction of three histories, holding each source unit together."""
from credit import HERE,phase,load,SIDES,plan,worlds,rollout,unpack
import sys
import json

prior=load(phase(44)/"analyze.py","audit44")
prev=prior.prev
CORE=("adapt","relation","diffuse","filter","recent")
REFS=CORE+("switch_state","switch_memory","equal","static","between","local","nearest","dual")


def effects(rows):
    return dict(total=prev.performance(rows),paired=prev.compare(rows,"switch",REFS,490))


def evaluate(calls,expected,info):
    records=[]
    bindings=[]
    out={"cost":info}
    assert len(calls)==info["read"]==13824
    assert all(set(c)==set(prev.key(c)) for c in calls)
    for side in SIDES:
        stream=unpack(calls,side)
        seen,b,r=prev.score(stream,iter(expected[side]),"49",side,plan,worlds,rollout)
        assert len(r)==17280 and len(b)==8640 and len(seen)==6912
        side_stats=out[side]=effects(r)
        side_stats["read"]=dict(status=sum(x["status_ok"] for x in seen),
                                scope=sum(x["dual"]==x["truth"] for x in seen))
        for key in ("kind","changed","form","domain"):
            side_stats[key]={str(v):prev.performance([t for t in r if t[key]==v]) for v in sorted({t[key] for t in r})}
        side_stats["period"]={str(k):effects([t for t in r if k<=t["cycle"]<k+4]) for k in (8,12)}
        side_stats["credit"]={str(i):sum(x["credit"] for x in b if x["cycle"]==i)/1080 for i in range(8,16)}
        side_stats["posterior"]={str(i):sum(x["current"] for x in b if x["cycle"]==i)/1080 for i in range(8,16)}
        records.extend(dict(side=side,**t) for t in r)
        bindings.extend(dict(side=side,**t) for t in b)
    assert len(bindings)==info["bindings"]==25920
    for j in range(17280):
        match=[records[j+k*17280] for k in range(3)]
        assert all(len({v[a] for v in match})==1 for a in
                   ("domain","form","index","kind","cycle","step","site","stage"))
    main=records[:34560]
    out["main"]=effects(main)
    out["changed"]=effects([r for r in records if r["changed"]])
    out["unchanged"]=effects([r for r in records if not r["changed"]])
    out["total"]=effects(records)
    out["transitions"]={k:dict(
        fixed=sum(r["ok"]["switch"] and not r["ok"][k] for r in records),
        broken=sum(r["ok"][k] and not r["ok"]["switch"] for r in records))
        for k in REFS}
    score=out["total"]["paired"]
    out["passed"]=dict(primary=score["adapt"][1]>0 and score["relation"][1]>0 and
                       out["overlap"]["paired"]["relation"][1]>0,
                       within=out["overlap"]["paired"]["adapt"][1]>=-.01 and
                       out["main"]["paired"]["relation"][1]>=-.01,
                       dynamic=score["equal"][1]>0,reset=score["static"][1]>0,
                       prefix=score["between"][1]>0,semantics=score["switch_state"][1]>0,
                       parameters=score["switch_memory"][1]>0)
    return out,bindings,records


def main():
    if sys.argv[1:]==["replay"]:
        dest=HERE/"recorded"
        calls=prior.read_gzip(dest/"calls.jsonl.gz")
        expected={k:[] for k in SIDES}
        for r in prior.read_gzip(dest/"bindings.jsonl.gz"):
            side=r.pop("side")
            expected[side].append(r)
        saved=json.loads((dest/"summary.json").read_text())
        out,_,_=evaluate(calls,expected,saved["cost"])
        assert out==saved
    else:
        calls=list(map(json.loads,(HERE/"calls.jsonl").read_text().splitlines()))
        expected={s:list(map(json.loads,(HERE/("decisions-"+s+".jsonl")).read_text().splitlines()))
                  for s in SIDES}
        out,b,q=evaluate(calls,expected,json.loads((HERE/"complete.json").read_text()))
        dest=HERE/"export"
        dest.mkdir(exist_ok=True)
        for name,items in (("calls",calls),("bindings",b),("queries",q)):
            prev.write(dest/(name+".jsonl.gz"),items)
        (dest/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["passed"],out["total"]["paired"])
    print(out["overlap"]["paired"]["adapt"])


if __name__=="__main__":
    main()
