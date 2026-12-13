"""Reconstruct matched removals, purchases, exchange values and intervals from public records."""
from plan98 import (stage,WORLDS,SEEDS,FEW,ARMS,TRIO,PAIR,TEMP,MATCHED,Allocator,stream,world,deliver)
from material98 import labels,DOMAIN,generate,tables
from measure94 import check_id,Ledger,charge,same,save_or_check,interval
from collections import Counter,defaultdict
import json
import math


def stats(ledger,key,arms,intents=False):
    domain=ledger.w=="moving" and not intents
    clusters=defaultdict(Counter)
    for target,r in sorted(ledger.rows[key].items()):
        clusters[DOMAIN[target] if domain else target].update(r)
    total=Counter()
    for c in clusters.values():
        total.update(c)
    diff={}
    for a in arms[1:]:
        units={j:[d["swap"]-d[a],d["n"]] for j,d in sorted(clusters.items())}
        diff["swap-"+a]=interval({0:units},980)
    return dict(n=total["n"],clusters=len(clusters),correct={a:total[a] for a in arms},
                diff=diff,discordant=ledger.tallies[key])


def reference():
    path=stage(98)/"recorded"/"decisions.jsonl"
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            if r[0] in FEW:
                yield r


def replay(rule,t,block,native,event,feedback,previous):
    k=len(feedback["table"])
    for r in block:
        check_id(r[0],k)
        if r[1] is not None:
            check_id(r[1],k)
        else:
            assert r[3] is None
    if not t:
        assert all(len(r)==6 and r[2:]==[None,None,1,r[1]] and r[1] is not None for r in block)
        assert not event["control"] and not event["checkpoints"]
        assert event["retained"]==len(block)
        return
    chosen,groups=rule.choose(t,[r[2] for r in block])
    assert chosen==[i for i,r in enumerate(block) if r[1] is not None]
    assert event["retained"]==previous+len(chosen)
    rows=[r[:6] for r in block]
    assert rows==deliver([r[:4] for r in block],rule.gate)
    start=8 if native else 6
    n=4 if rule.mode in TEMP and t>=2 else 0
    for r in block:
        assert len(r)==start+n
        if native:
            check_id(r[6],k)
            if r[1] is not None:
                check_id(r[7],k)
            else:
                assert r[7] is None
        for v in r[start:]:
            check_id(v,k)
    shadow=[[r[start+j] for r in block] for j in range(n)]
    short=[r[6] if native else r[0] for r in block]
    report=rule.observe(t,rows,groups,short,shadow,feedback)
    assert report==event["control"]
    checks=rule.subsets(chosen,groups) if t<=5 else []
    for g,(mask,rec) in enumerate(zip(checks,event["checkpoints"],strict=True)):
        removed=[i for i,b in zip(chosen,mask,strict=True) if not b]
        assert all(groups[i]==g for i in removed)
        assert sum(mask)==rec["kept"] and previous+sum(mask)==rec["retained"]
        if rule.mode in MATCHED:
            assert len(removed)==len(chosen)//16 and set(removed)<=rule.reserve
        else:
            assert len(removed)==report["now"][g][0]


def dataset(w,seeds,arms,steps,rows,mirror,gold,native,parts,seen):
    ledger=Ledger(w)
    pairs=tuple(("swap",a) for a in arms[1:])
    bills={a:Counter() for a in arms}
    fidelity={a:Counter() for a in arms}
    orders=[]
    for j,seed in enumerate(seeds):
        if world(seed)!=w:
            continue
        path=tables(seed)
        feedback=generate(seed,gold)
        rules={a:Allocator(a,seed) for a in arms}
        retained=0
        course=[]
        for t,ids in enumerate(stream(seed)):
            raw=[next(rows) for i in ids]
            assert all(r[:3]==[seed,t,i] and len(r)==len(arms)+3 for r,i in zip(raw,ids,strict=True))
            if not t:
                assert all(all(v==r[3] for v in r[4:]) for r in raw)
            if t in (1,2):
                assert all(all(r[3][:6]==r[3+i][:6] for i,a in enumerate(arms) if a!="low")
                           for r in raw)
            old,new=path[t:t+2]
            if native:
                ref=[next(mirror) for _ in ids]
                assert all(r[:3]==u[:3] for r,u in zip(raw,ref,strict=True))
            note=dict(t=t,n=len(ids),correct=Counter(),short=Counter(),changed={},activity={})
            for h,a in enumerate(arms):
                block=[r[3+h] for r in raw]
                event=steps[j][t][a]
                replay(rules[a],t,block,native,event,feedback[t],retained)
                charge(parts,seen,bills[a],seed,t,a,block,event,native)
                if t:
                    if native:
                        same(fidelity[a],block,[r[3+ARMS.index(a)] for r in ref])
                    control=event["control"]
                    note["changed"][a]=control["change"]
                    note["activity"][a]=[row[0] for row in control["now"]]
                    assert sum(note["activity"][a])==len(ids)//5
            retained+=len(ids)//5 if t else len(ids)
            for i,r in zip(ids,raw,strict=True):
                y=gold[i]
                def joint(z):
                    return int((old[z],new[z])==(old[y],new[y]))
                delivered={a:joint(z[5]) for a,z in zip(arms,r[3:],strict=True)}
                short={a:joint(z[0]) for a,z in zip(arms,r[3:],strict=True)}
                note["correct"].update(delivered)
                note["short"].update(short)
                if t>=1:
                    ledger.add("served",y,delivered,pairs)
                    ledger.add("fine",y,{a:int(z[5]==y) for a,z in zip(arms,r[3:],strict=True)})
                if t>=3:
                    ledger.add("solo",y,short,pairs)
                    ledger.add("solo_fine",y,{a:int(z[0]==y) for a,z in zip(arms,r[3:],strict=True)})
                if t>=4:
                    ledger.add("affected",y,short,pairs)
            course.append(note)
        orders.append(dict(seed=seed,steps=course))
    assert len(set(c["warm_q"] for c in bills.values()))==1
    for b in bills.values():
        b["seconds"]=sum(b[k] for k in ("forward","fit","controller","auxiliary"))
    result={k:stats(ledger,k,arms) for k in ("served","fine","solo","solo_fine","affected")}
    if w=="moving":
        for k in ("served","solo","affected"):
            result[k+"_intents"]=stats(ledger,k,arms,True)
    def lower(k,a):
        return result[k]["diff"]["swap-"+a][1]
    protect=lower("served","current")>=-.01
    transfer=lower("solo","current")>0
    if not native:
        protect=protect and lower("served","low")>=-.01
        transfer=transfer and lower("solo","shift")>0
    test=dict(protect=protect,transfer=transfer,main=protect and transfer)
    if "both" in arms:
        test["repair"]=lower("solo","current")>=-.01 and (
            lower("solo","both")>0 if w=="moving" else lower("solo","both")>=-.01)
    if native:
        test["agreement"]=all(c["agreement"]>=.99*c["n"] for c in fidelity.values())
    else:
        test["matched"]=lower("solo","bounded")>0
        test["limited"]=lower("solo","large")>0
    return dict(orders=orders,summary=result,agreement=fidelity,usage=bills,passed=test)


def analyze(records,cost,native,comparison=None,synthetic=None):
    seeds=tuple(cost["seeds"])
    arms=tuple(cost["arms"])
    assert native==cost["native"] and seeds==(FEW if native else SEEDS)
    assert arms in (PAIR,TRIO) if native else arms==ARMS
    assert len(cost["steps"])==len(seeds) and all(len(a)==7 for a in cost["steps"])
    parts={p["name"]:p for p in cost["parts"]}
    assert len(parts)==len(cost["parts"])
    seen=set()
    rows=iter(records)
    ref=reference() if native and comparison is None else iter(comparison or [])
    out={w:dataset(w,seeds,arms,cost["steps"],rows,ref,labels(w) if synthetic is None else synthetic[w],
                   native,parts,seen) for w in WORLDS}
    assert next(rows,None) is None and next(ref,None) is None and set(parts)==seen
    return dict(worlds=out,passed={a:all(d["passed"][a] for d in out.values()) for a in out["bank"]["passed"]})
