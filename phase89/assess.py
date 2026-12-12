"""Replay who was consulted, then score the unobserved dialogue states with identical service blocks."""
from design89 import (stage,HERE,ARMS,GROUPED,VIEWS,POLICIES,batches,positions)
from collections import Counter,defaultdict
import json
import math
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import save_or_check,stats

PAIRS=tuple(("local",a) for a in ARMS[:-1])+(("defined","name"),("defined","literal"),
    ("mix","low"),("low","name_low"),("low_adjust","low"),("name_adjust","name_mix"))


def state(row,target):
    n=target["n"]
    truth=target["truth"]
    out={}
    for j,a in enumerate(ARMS):
        full=(1<<n)-1
        seen=0
        correct=0
        early=late=0
        for v,y in zip(row[2],truth,strict=True):
            assert len(v)==len(ARMS) and type(v[j])==int and 0<=v[j]<=full
            seen|=v[j]
            correct+=int(seen==y)
            early+=int(seen==full and y!=full)
            late+=int(seen!=full and y==full)
        out[a]=dict(ok=int(correct==len(truth)),early=early,late=late,
                    first=int(row[2][0][j]==truth[0]),turns=correct)
    return dict(site=target["service"],answers=out)


def summarize(rows):
    trials=[dict(site=r["site"],stratum=0,**{a:m["ok"] for a,m in r["answers"].items()}) for r in rows]
    d=stats(trials,ARMS,PAIRS,890)
    d.update({k:{a:sum(r["answers"][a][k] for r in rows) for a in ARMS}
                  for k in ("early","late","first","turns")})
    return d


def keep(then,now):
    out={}
    for a in ARMS:
        people=[]
        for r,q in zip(then,now,strict=True):
            assert r["site"]==q["site"]
            people.append(dict(site=r["site"],stratum=0,before=r["answers"][a]["ok"],after=q["answers"][a]["ok"]))
        rec=stats(people,("before","after"),[("after","before")],890)
        rec["damaged"]=sum(x["before"]>x["after"] for x in people)
        rec["rescued"]=sum(x["before"]<x["after"] for x in people)
        out[a]=rec
    return out


def verify(records,refs,tag,trace,step,parts,expected,technical,usage,changes):
    assert max(len(r["truth"]) for r in refs)==len(trace)
    init=tag=="arrival0"
    arriving=tag.startswith("arrival")
    for t,entry in enumerate(trace):
        loc=[(j,k) for j,r in enumerate(refs) if len(r["truth"])>t for k in range(r["n"])]
        n=len(loc)
        groups=entry["groups"]
        assert n==len(groups)
        by={}
        for key,(j,k) in zip(groups,loc,strict=True):
            v=refs[j]["service"],refs[j]["n"],k
            assert by.setdefault(key,v)==v
        assert set(by)==set(range(len(by)))
        name=f"{tag}_{t}_"
        for a in (("long",*VIEWS) if init else ("long","literal",*VIEWS)):
            expected[name+a]=n
        if init:
            assert all(len(set(row[2][t][0:1]+row[2][t][2:]))==1 for row in records if len(row[2])>t)
            step+=1
            continue
        assert entry["step"]==step
        step+=1
        assert all(math.isfinite(u) and u>=0 for r in entry["gaps"] for u in r)
        chosen=positions(groups,*entry["gaps"],entry["step"])
        assert entry["chosen"]==chosen
        lookup={}
        selected={}
        for a,query in chosen.items():
            assert len(set(query))==len(query)==n//5
            used=lookup.setdefault(tuple(query),name+a if query else None)
            assert entry["used"][a]==used
            if used:
                expected[used]=len(query)
            selected[a]=set(query)
        assert len(entry["check"])==n
        if not arriving:
            expected[name+"verify"]=n
        if usage is not None:
            for a in ARMS:
                base=a if a in ("literal","long") else "name" if a.startswith("name") else "defined"
                tags=[name+base]
                timer=0.
                if a not in ("long","literal",*VIEWS):
                    policy="mix" if a=="pooled" else next((p for p,v in GROUPED.items() if v==a),a)
                    if entry["used"][policy]:
                        tags.append(entry["used"][policy])
                    timer=entry["scheduling"]+entry["computed"].get(a,0.)
                costs=usage[a]
                costs["extra_seconds"]+=timer
                for part in tags:
                    for col in ("n","tokens","seconds"):
                        costs[col]+=parts[part][col]
        calibrated={groups[j] for j in selected["mix"]}
        for i,(j,f) in enumerate(loc):
            r=records[j][2][t]
            p={a:(r[k]>>f)&1 for k,a in enumerate(ARMS)}
            queried={}
            for a in POLICIES:
                if i not in selected[a]:
                    assert p[a]==p["name" if a.startswith("name") else "defined"]
                else:
                    label=entry["used"][a]
                    assert queried.setdefault(label,p[a])==p[a]
                    if a in GROUPED:
                        assert p[GROUPED[a]]==p[a]
                    if a=="mix":
                        assert p["pooled"]==p[a]
            if groups[i] not in calibrated:
                assert p["local"]==p["defined"]
            check=entry["check"][i]
            if i in selected["mix"] or arriving:
                assert check==-1
            else:
                assert check in (0,1)
                technical.update(n=1,equal=int(1-check==p["local"]))
            if usage is not None:
                kind="selected" if i in selected["mix"] else "other"
                changes[kind].update(n=1,different=int(p["local"]!=p["defined"]))
    return step


def score(rows,cost):
    old=list(map(json.loads,(stage(71)/"recorded"/"decisions.jsonl").read_text().splitlines()))
    train,dev=old[:5477],old[5477:]
    tr,dv=[batches([q["service"] for q in r]) for r in (train,dev)]
    by_name={}
    offset=step=0
    expected={}
    parts={r["name"]:r for r in cost["parts"]}
    assert len(parts)==len(cost["parts"])
    checks=Counter()
    service=defaultdict(Counter)
    changes=defaultdict(Counter)
    use={a:Counter() for a in ARMS}
    def group(name,idx,source):
        nonlocal offset,step
        answer=rows[offset:offset+len(idx)]
        offset+=len(idx)
        assert [r[:2] for r in answer]==[[name,i] for i in idx]
        target=[source[i] for i in idx]
        live=source is train and name!="arrival0"
        step=verify(answer,target,name,cost["waves"][name],step,parts,expected,checks,use if live else None,changes)
        result=[]
        for row,ref in zip(answer,target,strict=True):
            q=state(row,ref)
            result.append(q)
            if live:
                site=service[q["site"]]
                prediction=q["answers"]
                base=prediction["defined"]["ok"]
                fast=prediction["local"]["ok"]
                consult=prediction["mix"]["ok"]
                site.update(n=1,**{a:prediction[a]["ok"] for a in ARMS})
                site.update(direct_help=int(consult>base),direct_harm=int(consult<base),
                            indirect_help=int(fast>consult),indirect_harm=int(fast<consult))
                if q["site"]==8:
                    assert ref["n"]==2
                    def first(values):
                        return next((i for i,p in enumerate(values) if p&1),99)
                    y=first(ref["truth"])
                    for i,a in enumerate(ARMS):
                        z=first([v[i] for v in row[2]])
                        site[a+"_late"]+=int(z>y)
                        site[a+"_early"]+=int(z<y)
        by_name[name]=result
    for t in range(7):
        group(f"arrival{t}",tr[t],train)
        group(f"dev{t}",dv[t],dev)
        f=cost["fitting"][t]
        assert f["fields"]==sum(train[j]["n"] for j in tr[t])
        assert f["items"]==sum(train[j]["n"]*len(train[j]["truth"]) for j in tr[t])
    for t in range(6):
        group(f"last{t}",dv[t],dev)
    assert step==cost["counter"] and offset==len(rows)==7397
    assert expected=={k:v["n"] for k,v in parts.items()}
    current=sum([by_name[f"arrival{j}"] for j in range(1,7)],[])
    then=sum([by_name[f"dev{j}"] for j in range(6)],[])
    now=sum([by_name[f"last{j}"] for j in range(6)],[])
    assert len(current)==4899 and len(then)==len(now)==880
    compare=dict(joint=summarize(current),initial=summarize(by_name["arrival0"]),
                 immediate=summarize(then+by_name["dev6"]),final=summarize(now+by_name["dev6"]))
    retention=keep(then,now)
    for value in use.values():
        value["total"]=value["seconds"]+value["extra_seconds"]
    gap=compare["joint"]["diff"]
    passed=dict(fidelity=checks["equal"]>=.99*checks["n"],retention=retention["local"]["diff"]["after-before"][1]>=-.01,
        quality=all(gap["local-"+k][1]>0 for k in ("name_adjust","mix","defined")) and gap["local-long"][1]>=-.01,
        cost=all(use["local"][key]<use["long"][key] for key in ("tokens","total")),
        field=gap["local-pooled"][1]>0,definition=gap["defined-name"][1]>0,
        quota=all(gap["local-"+k][1]>0 for k in ("low_adjust","random_adjust")))
    passed["primary"]=all(passed[k] for k in ("fidelity","retention","quality","cost"))
    return dict(passed=passed,summary=compare,usage=use,retention=retention,checks=checks,
                by_service=service,changes=changes)


if __name__=="__main__":
    save_or_check(HERE,score)
