"""Reconstruct the exact call schedule, then evaluate intact dialogues. No GT is used by the worker."""
from spec78 import HERE,stage,TRAIN,DEPLOY,ARMS,batches,random
from collections import defaultdict,Counter
import json
import math
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import save_or_check,stats

PAIRS=tuple(("pooled",a) for a in DEPLOY if a!="pooled")+tuple(("restore",a) for a in
      ("pooled","random","long","early"))+(("early","long"),("given","asked"))


def keyrecord(row,ref):
    masks=row[2]
    answers={}
    n=ref["n"]
    truth=ref["truth"]
    full=(1<<n)-1
    assert len(truth)==len(masks) and all(len(v)==len(ARMS) for v in masks)
    for j,a in enumerate(ARMS):
        state=0
        ok=early=late=0
        for v,y in zip(masks,truth,strict=True):
            assert type(v[j])==int and 0<=v[j]<=full
            state|=v[j]
            early+=int(state==full and y!=full)
            late+=int(state!=full and y==full)
            ok+=int(state==y)
        answers[a]=dict(turn=ok,all=int(ok==len(masks)),early=early,late=late)
    return dict(site=ref["service"],outputs=answers,turns=len(truth),fields=n)


def onset(row,ref):
    out=Counter()
    assert len(row)==4 and len(row[3])==ref["n"]
    for i,est in enumerate(row[3]):
        first=next(j for j,v in enumerate(ref["truth"]) if (v>>i)&1)
        assert len(est)==len(TRAIN) and all(type(t)==int and 0<=t<len(ref["truth"]) for t in est)
        for a,j in zip(TRAIN,est,strict=True):
            out[a]+=int(j==first)
        out["early"]+=int(ref["last"][i]==first)
        out["agree"]+=int(est[0]==est[1])
        out["n"]+=1
    return out


def totals(rows):
    return dict(n=len(rows),turns=sum(r["turns"] for r in rows),
      **{v:{a:sum(r["outputs"][a][v] for r in rows) for a in ARMS} for v in ("all","turn","early","late")})


def summary(rows):
    d=[dict(site=r["site"],stratum=0,**{a:r["outputs"][a]["all"] for a in ARMS}) for r in rows]
    return stats(d,ARMS,PAIRS,780)


def preserve(then,now):
    assert len(then)==len(now)
    out={}
    for a in ARMS:
        pairs=[]
        for x,y in zip(then,now,strict=True):
            assert x["site"]==y["site"]
            pairs.append(dict(site=x["site"],stratum=0,then=x["outputs"][a]["all"],now=y["outputs"][a]["all"]))
        out[a]=stats(pairs,("now","then"),[("now","then")],780)
    return out


def check(name,pred,ref,budget,rand,expected):
    init=name=="arrival0"
    steps=max(len(r["truth"]) for r in ref)
    assert len(budget)==steps
    for t,record in enumerate(budget):
        loc=[(i,k) for i,r in enumerate(ref) if t<len(r["truth"]) for k in range(r["n"])]
        n=len(loc)
        for a in DEPLOY[:2] if init else DEPLOY:
            expected[f"{name}_{t}_{a}"]=n
        if init:
            assert record=={} and all(len(set(p[2][t][2:]+p[2][t][:1]))==1
                                      for p in pred if len(p[2])>t)
            continue
        gap=record["gap"]
        assert len(gap)==n and all(math.isfinite(x) and x>=0 for x in gap)
        choices={"restore":sorted(range(n),key=lambda i:gap[i])[:n//5],"random":rand.sample(range(n),n//5)}
        for a,ids in choices.items():
            assert sorted(ids)==record[a]
            if ids:
                expected[f"{name}_{t}_{a}"]=len(ids)
            sel=set(ids)
            for j,(i,k) in enumerate(loc):
                if j not in sel:
                    p=pred[i][2][t]
                    assert not ((p[ARMS.index(a)]^p[ARMS.index("pooled")])>>k)&1


def assess_time(parts,names):
    # One alternative processes every field, with an optional real second pass.
    p={a:Counter() for a in ARMS}
    for r in parts:
        tail=r["name"].split("_")
        if tail[0] in names:
            for a in ARMS:
                if tail[-1]==a or (a in ("restore","random") and tail[-1]=="pooled"):
                    for k in ("n","tokens","seconds"):
                        p[a][k]+=r[k]
    return p


def score(rows,cost):
    refs=list(map(json.loads,(stage(71)/"recorded"/"decisions.jsonl").read_text().splitlines()))
    tr,dv=refs[:5477],refs[5477:]
    history,dev=[batches([r["service"] for r in group]) for group in (tr,dv)]
    rng=random.Random(781)
    seq={}
    timings=Counter()
    offset=0
    expected={}
    def process(name,ids,data):
        nonlocal offset
        pred=rows[offset:offset+len(ids)]
        offset+=len(ids)
        assert [p[:2] for p in pred]==[[name,i] for i in ids]
        ref=[data[i] for i in ids]
        check(name,pred,ref,cost["selection"][name],rng,expected)
        seq[name]=[keyrecord(p,r) for p,r in zip(pred,ref,strict=True)]
        if data is tr:
            for p,r in zip(pred,ref,strict=True):
                timings.update(onset(p,r))
        else:
            assert all(len(p)==3 for p in pred)
    for t,ids in enumerate(history):
        process(f"arrival{t}",ids,tr)
        record=cost["stages"][t]
        n=sum(tr[i]["n"] for i in ids)
        q=sum(tr[i]["n"]*len(tr[i]["truth"]) for i in ids)
        assert (record["fields"],record["slots"],record["follows"])==(n,q,q-n)
        if q>n:
            expected[f"teacher_{t}"]=q-n
        process(f"dev{t}",dev[t],dv)
    for k in range(6):
        process(f"last{k}",dev[k],dv)
    assert len(rows)==offset and set(seq)==set(cost["selection"]) and timings["n"]==12351
    assert {p["name"]:p["n"] for p in cost["parts"]}==expected and len(cost["parts"])==len(expected)
    names=[f"arrival{i}" for i in range(1,7)]
    current=sum([seq[n] for n in names],[])
    then=sum([seq[f"dev{i}"] for i in range(6)],[])
    now=sum([seq[f"last{i}"] for i in range(6)],[])
    final=now+seq["dev6"]
    prior=then+seq["dev6"]
    used=assess_time(cost["parts"],names)
    change=preserve(then,now)
    s=dict(joint=summary(current),final=summary(final),immediate=summary(prior),initial=summary(seq["arrival0"]))
    diff=s["joint"]["diff"]
    gates=dict(main=all(diff["pooled-"+k][1]>0 for k in ("short","given","asked")) and
               all(diff["pooled-"+k][1]>=-.01 for k in ("long","early")) and
               used["pooled"]["tokens"]<used["long"]["tokens"],
               both=all(diff["pooled-"+k][1]>0 for k in ("hard","linear")),
               restore=all(diff["restore-"+k][1]>0 for k in ("pooled","random")) and
               diff["restore-long"][1]>=-.01 and used["restore"]["tokens"]<used["long"]["tokens"],
               retention=change["pooled"]["diff"]["now-then"][1]>=-.01)
    return dict(summary=s,passed=gates,onset=timings,usage=used,retention=change,
                raw=totals(current),final=totals(final),groups={n:totals(v) for n,v in seq.items()})


if __name__=="__main__":
    save_or_check(HERE,score)
