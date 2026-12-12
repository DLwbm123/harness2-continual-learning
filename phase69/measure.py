"""External confirmation. The model process never sees the scoring fields."""
from multidata import DOMAIN,HERE,ROOT
from multisource import revisions
from analysis58 import offline,stats
from collections import Counter
import random
import json
import math

BASE=("frozen","vote","long","uniform","own","short")
ARMS=(*BASE,"restore","random")
PAIRS=(("restore","short"),("restore","random"),("restore","long"),("restore","frozen"),
       ("short","long"),("short","own"),("short","uniform"),("long","vote"),("long","frozen"))
WORLDS=("domain","moving")


def prepare(where):
    folder=ROOT/"runs"/where.name
    ref=json.loads((folder/"reference.json").read_text())
    rows=list(map(json.loads,(folder/"decisions.jsonl").read_text().splitlines()))
    cost=json.loads((folder/"complete.json").read_text())
    cost["source"]=ref["summary"]
    for r,i in zip(rows,ref["train"]+ref["test"],strict=True):
        assert set(r)=={"step",*WORLDS}
        r.update(index=i,target=ref["labels"][str(i)])
    return rows,cost


def usage(cost,n,name):
    parts={p["name"]:p for p in cost["parts"]}
    assert len(parts)==len(cost["parts"])==7*(len(ARMS)*2+2)
    result={}
    for a in (*ARMS,"history_long","history_short"):
        if a in ARMS:
            seq=[parts[f"{name}{t}_{a}"] for t in range(7)]
            assert all(p["n"]==(n//5 if a in ("random","restore") else n) for p in seq)
        else:
            seq=[parts[f"h{t}_{a[8:]}"] for t in range(7)]
            assert [p["n"] for p in seq]==cost["history_lengths"]
        entry={k:sum(p[k] for p in seq) for k in ("n","tokens","seconds")}
        if a in ("restore","random"):
            entry={k:v+result["short"][k] for k,v in entry.items()}
        result[a]=entry
    return result


def measure(name,train,end,cost):
    maps=[DOMAIN]*8 if name=="domain" else revisions()
    anchor="fine" if name=="domain" else "joint"
    hist=[]
    for t in range(7):
        part=[r for r in train if r["step"]==t]
        assert len(part)==cost["history_lengths"][t]
        hist.append(dict(n=len(part),correct={a:sum(maps[t][r[name][a]]==maps[t][r["target"]] for r in part)
                       for a in BASE}))
        for r in part:
            b=r[name]
            assert set(b)=={*BASE,"teacher_label","own_label"} and all(type(i)==int and 0<=i<150 for i in b.values())
            assert all(maps[t][b[k]]==maps[t][r["target"]] for k in ("teacher_label","own_label"))
    assert sum(r[name]["teacher_label"]!=r[name]["own_label"] for r in train)==cost["updates"][-1][name]["different"]
    quality={k:sum(r[name][k]==r["target"] for r in train) for k in ("teacher_label","own_label")}
    rng=random.Random(691)
    blocks=[]
    by_time=[]
    impact={k:Counter() for k in ("restore","random")}
    for t in range(7):
        old,new=maps[t:t+2]
        selected=[r[name][t] for r in end]
        assert all(set(p)=={*ARMS,"gap","restore_chosen","random_chosen"} and
                   math.isfinite(p["gap"]) and p["gap"]>=0 and all(type(p[a])==int and 0<=p[a]<150 for a in ARMS)
                   for p in selected)
        n=len(selected)
        low=sorted(range(n),key=lambda i:selected[i]["gap"])[:n//5]
        for a,ids in (("restore",low),("random",rng.sample(range(n),n//5))):
            assert set(ids)=={j for j,p in enumerate(selected) if p[a+"_chosen"]}
            assert all(p[a]==p["short"] for p in selected if not p[a+"_chosen"])
        block=[]
        for r,p in zip(end,selected,strict=True):
            y=r["target"]
            rec=dict(site=DOMAIN[y],intent=y,changed=old[y]!=new[y],fine={a:p[a]==y for a in ARMS},
                     old={a:old[p[a]]==old[y] for a in ARMS},new={a:new[p[a]]==new[y] for a in ARMS},
                     joint={a:(old[p[a]],new[p[a]])==(old[y],new[y]) for a in ARMS})
            block.append(rec)
            flags=rec[anchor]
            for a,c in impact.items():
                if p[a+"_chosen"]:
                    c["chosen"]+=1
                    c["fixed"]+=int(flags[a] and not flags["short"])
                    c["harmed"]+=int(flags["short"] and not flags[a])
                    c["disagreement"]+=int(p[a]!=p["long"])
        by_time.append({k:{a:sum(r[k][a] for r in block) for a in ARMS} for k in ("fine","joint")})
        blocks.append(block)
    all_rows=sum(blocks,[])
    def calculate(items,key,cluster="site"):
        return stats([dict(site=r[cluster],stratum=0,**r[key]) for r in items],ARMS,PAIRS,690)
    summary={k:calculate(all_rows,k) for k in ("fine","joint","old","new")}
    summary["sensitivity"]=calculate(all_rows,anchor,"intent")
    summary["final"]=calculate(blocks[-1],anchor)
    if name=="moving":
        for k,f in (("changed",True),("retained",False)):
            summary[k]=calculate([r for r in all_rows if r["changed"]==f],anchor)
    spend=usage(cost,len(end),name)
    d=summary[anchor]["diff"]
    ratio=lambda a:spend[a]["tokens"]/spend["long"]["tokens"]
    passed=dict(short=all(d["short-"+k][1]>0 for k in ("own","uniform"))
                      and d["short-long"][1]>=-.01 and ratio("short")<=.30,
                restore=all(d["restore-"+k][1]>0 for k in ("short","random"))
                      and d["restore-long"][1]>=-.01 and ratio("restore")<=.4
                      and spend["restore"]["seconds"]<spend["long"]["seconds"])
    return dict(summary=summary,passed=passed,by_time=by_time,history=hist,quality=quality,
                impact={k:dict(v) for k,v in impact.items()},usage=spend)


def score(rows,cost):
    n=sum(cost["history_lengths"])
    train,end=rows[:n],rows[n:]
    assert len(end)==cost["source"]["validation"]["retained"]==cost["dev"]
    assert n==cost["source"]["train"]["retained"]
    assert all(set(r)=={"step","target","index",*WORLDS} and 0<=r["target"]<150 for r in rows)
    assert len({r["index"] for r in rows})==len(rows)
    assert all(0<=r["index"]<15250 for r in train)
    assert all(15250<=r["index"]<18350 and r["step"]==7 and all(len(r[w])==7 for w in WORLDS) for r in end)
    assert len({r["target"] for r in end})==150
    assert [r["step"] for r in train]==[t for t,size in enumerate(cost["history_lengths"]) for _ in range(size)]
    assert all(r["domain"][t]["frozen"]==r["moving"][t]["frozen"] for t in range(7) for r in end)
    out={a:measure(a,train,end,cost) for a in WORLDS}
    passed={k:all(out[a]["passed"][k] for a in WORLDS) for k in ("short","restore")}
    return dict(worlds=out,passed=passed)


if __name__=="__main__":
    offline(HERE,score,prepare)
