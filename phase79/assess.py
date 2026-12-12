"""One-time merge after exit. Resample intact intent/domain blocks, including all snapshots."""
from plan79 import HERE,ROOT,stage,WORLDS,ARMS,CORE,selection
from plan77 import policy
import json
import math
import random
import sys
from collections import Counter
sys.path.insert(0,str(stage(69)))
from multisource import revisions,DOMAIN
from analysis58 import plans,stats,offline

PAIRS=tuple(("paired",a) for a in ARMS if a!="paired")+(
    ("short","long"),("short","vote"),("short","frozen"),("short","uniform"),("short","own"),
    ("short","anchor"),("short","mimic"),("anchor","mimic"),("anchor","frozen"),
    ("fixed","long"),("fixed","short"),("fixed","random"),("fixed","vote"),("long","vote"))


def prepare(where):
    data=ROOT/"runs"/where.name
    rows=list(map(json.loads,(data/"decisions.jsonl").read_text().splitlines()))
    cost=json.loads((data/"complete.json").read_text())
    cost["evaluation"]=json.loads((data/"reference.json").read_text())
    return rows,cost


def paired(rows,key,group="site"):
    items=[dict(stratum=0,site=r[group],**r[key]) for r in rows]
    return stats(items,ARMS,PAIRS,790)


def success(x,usage):
    d=x["diff"]
    def lower(a,b):
        return d[a+"-"+b][1]
    def ratio(a):
        return usage[a]["tokens"]/usage["long"]["tokens"]
    def faster(a):
        return usage[a]["seconds"]<usage["long"]["seconds"]
    return dict(shared=all(lower("paired",a)>0 for a in ("frozen","vote")) and
                       all(lower("paired",a)>=-.01 for a in ("long","fixed")) and
                       ratio("paired")<=.4 and faster("paired"),
                withdraw=all(lower("short",a)>0 for a in ("uniform","own")) and
                         lower("short","long")>=-.01 and ratio("short")<=.3,
                fixed=all(lower("fixed",a)>0 for a in ("short","random")) and
                      lower("fixed","long")>=-.01 and ratio("fixed")<=.4 and faster("fixed"),
                teaching=lower("short","own")>0,receipt=lower("anchor","mimic")>0,
                revision=lower("short","anchor")>0)


def evaluate(it,cost,world,parts,expected):
    bank=world=="bank"
    stable=world=="domain"
    raw=cost["evaluation"]["bank" if bank else "clinc"]
    y=[p[1] for p in raw["rows"]]
    n=len(y)
    assert raw["n"]==n and raw["total"]==n+sum(raw["dropped"].values())==(3080 if bank else 5500)
    labels=77 if bank else 150
    assert set(y)==set(range(labels))
    orig={i for i,_ in raw["rows"]}
    assert min(orig)>=0 and max(orig)<raw["total"] and len(orig)==n
    tables=plans(580) if bank else [DOMAIN]*8 if stable else revisions()
    base=9048 if bank else 14972
    rng=random.Random(641 if bank else 691)
    counts={a:Counter() for a in ARMS[8:]}
    times=[]
    joint=[]
    outcome="fine" if stable else "joint"
    usage={a:Counter() for a in ARMS}
    def charge(arm,tag):
        for key in ("tokens","seconds","n"):
            usage[arm][key]+=parts[tag][key]
    check=[]
    for t in range(7):
        name=f"{world}_{t}"
        old,new=tables[t:t+2]
        training=cost["training"][world][t]
        assert training["n"]==base*(t+1)//7
        q=policy(training["details"])["paired"]
        assert q==training["q"] and (not stable or training["changed"]==0)
        gap=[]
        group=[]
        for i,v in enumerate(y):
            w,step,index,g,*answers=next(it)
            assert (w,step,index)==(world,t,i) and math.isfinite(g) and g>=0
            assert len(answers)==len(ARMS) and all(type(x)==int and 0<=x<labels for x in answers)
            p=dict(zip(ARMS,answers))
            gap.append(g)
            group.append(dict(site=v if bank else DOMAIN[v],intent=v,changed=old[v]!=new[v],p=p,
                fine={a:r==v for a,r in p.items()},joint={a:(old[v],new[v])==(old[r],new[r]) for a,r in p.items()}))
        if stable:
            assert all(r["p"]["short"]==r["p"]["anchor"] for r in group)
        choices=selection(gap,q,rng)
        seen={}
        for a in CORE:
            k=name+"_"+a
            expected[k]=n
            charge(a,k)
        for a,ids in choices.items():
            charge(a,name+"_short")
            key=tuple(ids)
            if ids:
                if key not in seen:
                    seen[key]=name+"_"+a
                    expected[seen[key]]=len(ids)
                charge(a,seen[key])
            assert training["uses"][a]==seen.get(key)
            selected=set(ids)
            for i,r in enumerate(group):
                if i not in selected:
                    assert r["p"][a]==r["p"]["short"]
                else:
                    z=r[outcome]
                    c=counts[a]
                    c["calls"]+=1
                    c["corrected"]+=int(z[a] and not z["short"])
                    c["lost"]+=int(z["short"] and not z[a])
                    c["repack"]+=int(r["p"][a]!=r["p"]["long"])
                    ref=seen[key].removeprefix(name+"_")
                    assert r["p"][a]==r["p"][ref]
        times.append(dict(q=q,n=n,**{k:{a:sum(int(r[k][a]) for r in group) for a in ARMS}
                                    for k in ("fine","joint")}))
        check.append([r["p"]["frozen"] for r in group])
        joint.extend(group)
    assert all(x==check[0] for x in check)
    assert all(usage[a]["n"]==7*n+counts[a]["calls"] for a in counts)
    both={s:paired(joint,s) for s in ("joint","fine")}
    both["final"]=paired(group,outcome)
    if not bank:
        both["sensitivity"]=paired(joint,outcome,"intent")
    if not stable:
        for key,flag in (("changed",True),("retained",False)):
            both[key]=paired([r for r in joint if r["changed"]==flag],"joint")
    overlap={a:Counter(str(int(r[outcome][a]))+str(int(r[outcome]["vote"])) for r in joint)
             for a in ("paired","short","long","fixed")}
    gates=success(both[outcome],usage)
    lo=both[outcome]["diff"]["paired-short"][1]
    gates["over_short"]=lo>0 if bank else lo>=-.01
    if stable:
        gates["revision"]=None
    return dict(summary=both,primary=outcome,by_time=times,overlap=overlap,issues=counts,
                usage=usage,passed=gates),check[0]


def score(rows,cost):
    it=iter(rows)
    parts={p["name"]:p for p in cost["parts"]}
    expected={}
    out={}
    raw={}
    for w in WORLDS:
        out[w],raw[w]=evaluate(it,cost,w,parts,expected)
    assert raw["domain"]==raw["moving"] and next(it,None) is None
    assert {name:p["n"] for name,p in parts.items()}==expected and len(expected)==len(cost["parts"])
    def total(a):
        return sum(r["usage"][a]["tokens"] for r in out.values())
    gates=dict(unified=all(r["passed"]["shared"] and r["passed"]["over_short"] for r in out.values())
               and total("paired")<total("fixed"),
               replication64=out["bank"]["passed"]["fixed"],
               replication69=all(out[w]["passed"]["withdraw"] for w in ("domain","moving")),
               teaching=all(r["passed"]["teaching"] for r in out.values()),
               receipts=all(r["passed"]["receipt"] for r in out.values()),
               revision=all(out[w]["passed"]["revision"] for w in ("bank","moving")))
    return dict(worlds=out,passed=gates)


if __name__=="__main__":
    offline(HERE,score,prepare)
