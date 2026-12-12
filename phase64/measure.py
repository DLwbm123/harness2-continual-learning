"""Score curriculum and escalation after process exit with no customer text."""
from pathlib import Path
import sys
import random
import math
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from analysis58 import offline,check,stats,arrival

BASE=("frozen","vote","long","uniform","own","short")
ARMS=(*BASE,"restore","random")
PAIRS=tuple(("short",a) for a in BASE[:-1])+(("restore","short"),("restore","random"),
        ("restore","long"),("restore","vote"),("long","vote"))


def usage(cost,n):
    by={p["name"]:p for p in cost["parts"]}
    assert len(by)==len(cost["parts"])==7*(len(ARMS)+1)
    output={}
    for a in (*ARMS,"history"):
        rows=[by[f"history{t}" if a=="history" else f"{t}_{a}"] for t in range(7)]
        if a!="history":
            assert all(p["n"]==(n//5 if a in ("restore","random") else n) for p in rows)
        else:
            assert sum(p["n"] for p in rows)==9048
        rec={k:sum(p[k] for p in rows) for k in ("tokens","n","seconds")}
        if a in ("restore","random"):
            rec={k:v+output["short"][k] for k,v in rec.items()}
        output[a]=rec
    return output


def score(rows,cost):
    train,end=rows[:9048],rows[9048:]
    final=[{k:r[k] for k in ("index","target","step")}|r["attempts"][-1] for r in end]
    tables=check(train+final,cost,BASE)
    assert len(end)==924 and set(Counter(r["target"] for r in end).values())=={12}
    assert all(set(r)=={"index","step","target","teacher_label","own_label",*BASE} for r in train)
    assert all(set(r)=={"index","step","target","attempts"} and len(r["attempts"])==7 for r in end)
    for r in train:
        table=tables[r["step"]]
        assert all(0<=r[key]<77 and table[r[key]]==table[r["target"]] for key in ("teacher_label","own_label"))
    assert sum(r["teacher_label"]!=r["own_label"] for r in train)==cost["updates"][-1]["different"]
    quality={k:sum(r[k]==r["target"] for r in train) for k in ("teacher_label","own_label")}
    history=arrival(train,tables,BASE)
    rng=random.Random(641)
    records=[]
    per=[]
    impact={a:Counter() for a in ("restore","random","long")}
    for t in range(7):
        old,new=tables[t:t+2]
        predicted=[r["attempts"][t] for r in end]
        n=len(predicted)
        assert all(set(p)=={*ARMS,"gap","restore_chosen","random_chosen"} and
                   math.isfinite(p["gap"]) and p["gap"]>=0 and all(type(p[a])==int and 0<=p[a]<77 for a in ARMS)
                   for p in predicted)
        order=sorted(range(n),key=lambda i:predicted[i]["gap"])
        for a,ids in (("restore",order[:n//5]),("random",rng.sample(range(n),n//5))):
            assert set(ids)=={i for i,p in enumerate(predicted) if p[a+"_chosen"]}
            assert all(p[a]==p["short"] for p in predicted if not p[a+"_chosen"])
        block=[]
        for r,p in zip(end,predicted,strict=True):
            y=r["target"]
            flags={a:(old[y],new[y])==(old[p[a]],new[p[a]]) for a in ARMS}
            item=dict(site=y,stratum=0,changed=old[y]!=new[y],joint=flags,
                      fine={a:p[a]==y for a in ARMS})
            for a,d in impact.items():
                if a!="long" and not p[a+"_chosen"]:
                    continue
                d["calls"]+=1
                d["fixed"]+=int(flags[a] and not flags["short"])
                d["lost"]+=int(not flags[a] and flags["short"])
                d["shift"]+=int(p[a]!=p["long"])
                d["disagree"]+=int(p["short"]!=p["long"])
            block.append(item)
        per.append({k:{a:sum(r[k][a] for r in block) for a in ARMS} for k in ("fine","joint")})
        records.extend(block)
    def evaluate(group,key):
        return stats([dict(site=r["site"],stratum=0,**r[key]) for r in group],ARMS,PAIRS,640)
    out={k:evaluate(records,k) for k in ("joint","fine")}
    out["changed"]=evaluate([r for r in records if r["changed"]],"joint")
    out["retained"]=evaluate([r for r in records if not r["changed"]],"joint")
    out["final"]=evaluate(records[-len(end):],"joint")
    diff=out["joint"]["diff"]
    used=usage(cost,len(end))
    def ratio(a):
        return used[a]["tokens"]/used["long"]["tokens"]
    gates=dict(short=all(diff["short-"+k][1]>0 for k in ("uniform","own")) and
                     diff["short-long"][1]>=-.01 and ratio("short")<=.30,
               restore=all(diff["restore-"+k][1]>0 for k in ("short","random")) and
                       diff["restore-long"][1]>=-.01 and ratio("restore")<=.40 and
                       used["restore"]["seconds"]<used["long"]["seconds"])
    return dict(summary=out,passed=gates,history=history,quality=quality,by_time=per,
                usage=used,impact={a:dict(x) for a,x in impact.items()})


if __name__=="__main__":
    offline(HERE,score)
