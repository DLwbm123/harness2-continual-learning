"""Join reference fields only after saving model decisions, then re-execute each report."""
from pathlib import Path
from collections import defaultdict
import importlib.util
import json
import sys
from questions import OPS, requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PRIOR=ROOT/("phase45" if (ROOT/"phase45").exists() else "trial45")
spec=importlib.util.spec_from_file_location("stats45",PRIOR/"analyze.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
ARMS=("frozen","protect","soft","direct","raw_bound","lexical","known","registry")


def score(rows,exact=True):
    result=old.stats(rows,arm="registry",seed=480,reference=ARMS)
    if exact:
        del result["positive"]
        for a in ARMS:
            del result[a]["fp"],result[a]["fn"]
    return result


def check(rows,table,meta):
    assert len(table)==meta["documents"]==len({x["id"] for x in table})==880
    assert len({t["date"][:7] for t in table})==11
    assert all(t["date"].startswith("2026") for t in table)
    assert len(rows)==meta["requests"]==660
    assert meta["queries_per_pass"]==len(table)*3==len(rows)*4
    assert meta["outputs"]==6*len(table)*3+len(rows)
    cache={}
    for r,(batch,docs,k,f,menu) in zip(rows,requests(table),strict=True):
        assert (r["batch"],r["op"],r["form"],r["order"])==(batch,k,f,menu)
        assert [x["id"] for x in docs]==r["ids"]
        assert {x["date"][:7] for x in docs}=={r["month"]}
        assert r["choice"] in OPS and r["lexical_choice"] in OPS
        assert len(r["direct_choices"])==4 and all(t in OPS for t in r["direct_choices"])
        assert set(r["values"])==set(ARMS)==set(r["delivered"])
        assert len(r["truth"])==4 and all(type(v) is bool for v in r["truth"])
        for a in ARMS:
            flags=r["values"][a]
            assert len(flags)==4 and all(type(v) is bool for v in flags)
            assert sum(flags)==r["delivered"][a]
        cache[batch,k]=r["values"]["known"]
    for r in rows:
        for a,key in (("registry","choice"),("lexical","lexical_choice")):
            assert r["values"][a]==cache[r["batch"],r[key]]
    assert len({(i,r["choice"]) for r in rows for i in r["ids"]})==meta["actual_canonical_calls"]


def evaluate(rows,meta):
    batches=defaultdict(list)
    counted=[]
    items=[]
    for r in rows:
        truth=r["truth"]
        item=dict(date=r["month"],op=r["op"],label=True,
                  **{a:r["delivered"][a]==sum(truth) for a in ARMS})
        counted.append(item)
        batches[r["batch"]].append(item)
        for i,y in enumerate(truth):
            items.append(dict(date=r["month"],op=r["op"],label=y,
                              **{a:r["values"][a][i] for a in ARMS}))
    assert len(batches)==220 and all(tuple(r["op"] for r in group)==OPS for group in batches.values())
    triple=[dict(date=g[0]["date"],label=True,**{a:all(t[a] for t in g) for a in ARMS})
            for g in batches.values()]
    out=dict(all=score(counted),documents=score(items,False),all_three=score(triple),cost=meta)
    for op in OPS:
        out[op]=score([r for r in counted if r["op"]==op])
        out[op]["documents"]=score([r for r in items if r["op"]==op],False)
    out["cancellation"]={a:sum(r["truth"]!=r["values"][a] and sum(r["truth"])==r["delivered"][a]
                                  for r in rows) for a in ARMS}
    out["absolute_error"]={a:sum(abs(r["delivered"][a]-sum(r["truth"])) for r in rows) for a in ARMS}
    out["choice"]={}
    for a,key in (("registry","choice"),("lexical","lexical_choice")):
        match=[r for r in rows if r[key]==r["op"]]
        miss=[r for r in rows if r[key]!=r["op"]]
        out["choice"][a]=dict(correct=len(match),total=len(rows),
            correct_if_matched=sum(r["delivered"][a]==sum(r["truth"]) for r in match),
            correct_if_missed=sum(r["delivered"][a]==sum(r["truth"]) for r in miss),
            confusion=[[sum(r["op"]==k and r[key]==t for r in rows) for t in OPS] for k in OPS],
            by_form={k:[[sum(r["op"]==k and r["form"]==f and r[key]==t for r in rows)
                        for t in OPS] for f in range(6)] for k in OPS})
    out["choice"]["direct"]=dict(correct=sum(v==r["op"] for r in rows for v in r["direct_choices"]),
                                  total=len(items),mixed=sum(len(set(r["direct_choices"]))>1 for r in rows))
    out["by_month"]={m:{a:sum(r["date"]==m and r[a] for r in counted) for a in ARMS}
                     for m in sorted({r["date"] for r in counted})}
    p=out["all"]["paired"]
    out["passed"]=dict(primary=p["frozen"][1]>0 and p["direct"][1]>0,
                       known=p["known"][1]>=-.01,
                       **{k:p[k][1]>0 for k in ("protect","soft","lexical","raw_bound")})
    return out


def main():
    replay=sys.argv[1:]==["replay"]
    if replay:
        dest=HERE/"recorded"
        rows=old.load(dest/"decisions.jsonl")
        saved=json.loads((dest/"summary.json").read_text())
        meta=saved["cost"]
        table=json.loads((HERE/"manifest.json").read_text())
    else:
        rows=old.load(HERE/"decisions.jsonl")
        table=json.loads((HERE/"inputs.json").read_text())
        meta=json.loads((HERE/"complete.json").read_text())
        labels=json.loads((HERE/"labels.json").read_text())
        by={t["id"]:t for t in labels}
        assert len(labels)==len(by)==len(table) and set(by)=={t["id"] for t in table}
        for r in rows:
            assert "truth" not in r
            r["truth"]=[by[i][r["op"]] for i in r["ids"]]
    check(rows,table,meta)
    out=evaluate(rows,meta)
    if replay:
        assert out==saved
    else:
        dest=HERE/"export"
        dest.mkdir(exist_ok=True)
        (dest/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        (dest/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["all"]["paired"],out["passed"])


if __name__=="__main__":
    main()
