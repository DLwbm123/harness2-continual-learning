"""Verify chronological edits using only numeric pairs, alternatives and historical feedback."""
from pathlib import Path
import sys
import random
import math
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from analysis58 import offline,check,choices,arrival

ARMS=("base","ask","bare","examples","first","revision","admit")
PAIRS=(("revision","first"),("revision","examples"),("revision","bare"),("revision","base"),
       ("admit","base"),("admit","revision"),("ask","base"),("examples","bare"),("bare","base"))


def replay(rows,tables,cost):
    book={}
    counts=Counter()
    blocks=[]
    assert len(cost["events"])==8
    for t,event in enumerate(cost["events"]):
        part=[r for r in rows if r["step"]==t]
        ordered=sorted(part,key=lambda r:r["gap"])
        assert all(math.isfinite(r["gap"]) and r["gap"]>=0 for r in part) if t else all(r["gap"]==-1 for r in part)
        for k,r in enumerate(ordered):
            assert (r["alt"]!=-1)==(k<len(part)//4 and t>0)
        offered={tuple(sorted((r["alt"],r["base"]))) for r in part if r["alt"]!=-1}
        for p in event["created"]:
            pair=tuple(sorted(p))
            a,b=pair
            expected=[a,b] if random.Random(660+77*a+b).randrange(2) else [b,a]
            assert p==expected and pair in offered and pair not in book and 0<t<7
            book[pair]=[0,0,0,False]
        for r in part:
            assert set(r)=={"step","index","target","gap","alt","version","enabled",*ARMS}
            assert type(r["enabled"])==bool
            b=r["base"]
            if r["alt"]==-1:
                assert all(r[a]==b for a in ARMS) and r["version"]==-1 and not r["enabled"]
                continue
            assert 0<=r["alt"]<77 and r["alt"]!=b
            p=tuple(sorted((b,r["alt"])))
            assert all(r[a] in p for a in ARMS)
            counts["ask"]+=1
            if p not in book:
                assert all(r[a]==b for a in ARMS if a!="ask") and r["version"]==-1 and not r["enabled"]
                continue
            version,score,versus,attempted=book[p]
            assert r["version"]==version and r["enabled"]==(score>0 and versus>=0)
            assert r["bare"]==r["ask"] and (version or r["first"]==r["revision"])
            assert r["admit"]==(r["revision"] if r["enabled"] else b)
            counts["first"]+=1
            counts["examples"]+=1
            counts["revision"]+=version
        if t<7:
            table=tables[t]
            for r in part:
                if r["version"]<0:
                    continue
                p=tuple(sorted((r["base"],r["alt"])))
                def ok(a):
                    return int(table[r[a]]==table[r["target"]])
                book[p][1]+=ok("revision")-ok("base")
                book[p][2]+=ok("revision")-ok("bare")
        expect={p for p,s in book.items() if s[1]<0 and not s[3]} if t<7 else set()
        edited={tuple(sorted(p)) for p in event["modified"]}
        assert {tuple(sorted(p)) for p in event["attempted"]}==expect and edited<=expect
        for p in expect:
            book[p][3]=True
        for p in edited:
            book[p]=[1,0,0,True]
        active=[r for r in part if r["version"]>=0]
        blocks.append(dict(n=len(part),offered=sum(r["alt"]!=-1 for r in part),covered=len(active),
                           modified=sum(r["version"] for r in active),enabled=sum(r["enabled"] for r in part),
                           possible=sum(r["target"] in (r["base"],r["alt"]) for r in active),
                           created=len(event["created"]),tried=len(expect),rewritten=len(edited)))
    assert len(book)==cost["cards"]
    for a in ("ask","first","examples","revision"):
        assert counts[a]==cost["calls"].get(a,{}).get("n",0)
    for a,key in (("draft","created"),("rewrite","rewritten")):
        meta=cost["calls"].get(a,dict(n=0,invalid=0))
        assert meta["n"]-meta["invalid"]==sum(z[key] for z in blocks)
    return blocks


def score(rows,cost):
    tables=check(rows,cost,ARMS)
    assert len(rows)==9972 and len(cost["parts"])==1 and cost["parts"][0]["n"]==924
    train,end=rows[:9048],rows[9048:]
    assert set(Counter(r["target"] for r in end).values())=={12}
    blocks=replay(rows,tables,cost)
    out=choices(end,*tables[-2:],ARMS,PAIRS,660)
    diff=out["joint"]["diff"]
    gates=dict(writing=all(diff["revision-"+k][1]>0 for k in ("first","examples","bare")),
               selection=all(diff["admit-"+k][1]>0 for k in ("base","revision")))
    def ok(r,a):
        return all(t[r[a]]==t[r["target"]] for t in tables[-2:])
    effects={a:dict(fixed=sum(ok(r,a) and not ok(r,"base") for r in end),
                    harmed=sum(not ok(r,a) and ok(r,"base") for r in end)) for a in ARMS}
    return dict(summary=out,passed=gates,history=arrival(train,tables,ARMS),activity=blocks,effects=effects)


if __name__=="__main__":
    offline(HERE,score)
