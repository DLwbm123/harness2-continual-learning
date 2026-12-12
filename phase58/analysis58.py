"""Post-exit evaluation. Public results contain anonymous indices and decisions, never queries."""
from catalog import ROOT,HERE,plans
from collections import Counter,defaultdict
import json
import sys
sys.path.insert(0,str(ROOT/"phase53"))
from analysislib import stats

ARMS=("frozen","vote","hard","evidence")
PAIRS=(("evidence","frozen"),("evidence","hard"),("hard","frozen"),("evidence","vote"))


def prepare(path,steps=7):
    raw=ROOT/"runs"/path.name
    data=json.loads((raw/"reference.json").read_text())
    hist=data["train"]
    tests=data["test"]
    labels=data["labels"]
    assert len(set(hist+tests))==len(hist)+len(tests)
    rows=list(map(json.loads,(raw/"decisions.jsonl").read_text().splitlines()))
    assert len(rows)==len(hist)+len(tests)
    for r,i in zip(rows,hist+tests,strict=True):
        assert "target" not in r
        r["target"]=labels[i]
        r["index"]=i
    cost=json.loads((raw/"complete.json").read_text())
    return rows,cost


def check(rows,cost,arms,seed=580,n=9048):
    tables=plans(seed)
    assert len(set(r["index"] for r in rows))==len(rows)
    assert all(type(r[a])==int and 0<=r[a]<77 for r in rows for a in (*arms,"target"))
    assert all(r["step"]==7 for r in rows[n:])
    for j in range(7):
        table=tables[j]
        for r in rows[j*n//7:(j+1)*n//7]:
            assert r["step"]==j
            if "accepted" in r:
                assert table[r["target"]]==table[r["accepted"]]
    return tables


def arrival(rows,tables,arms):
    result=[]
    for t,table in enumerate(tables[:-1]):
        group=[x for x in rows if x["step"]==t]
        result.append(dict(n=len(group),correct={a:sum(table[x[a]]==table[x["target"]]
                            for x in group) for a in arms}))
    return result


def choices(end,old,new,arms,pairs,seed):
    def flag(r,kind):
        y=r["target"]
        z=dict(site=y,stratum=0)
        for a in arms:
            p=r[a]
            z[a]=dict(fine=p==y,old=old[p]==old[y],new=new[p]==new[y],
                      joint=(old[p],new[p])==(old[y],new[y]))[kind]
        return z
    def calc(group,key):
        return stats([flag(r,key) for r in group],arms,pairs,seed)
    out={k:calc(end,k) for k in ("fine","joint","old","new")}
    for k,changed in (("changed",True),("retained",False)):
        group=[r for r in end if (old[r["target"]]!=new[r["target"]])==changed]
        out[k]=calc(group,"joint")
    return out


def score(rows,cost):
    tables=check(rows,cost,ARMS)
    train,end=rows[:9048],rows[9048:]
    assert len(end)==924 and set(Counter(r["target"] for r in end).values())=={12}
    assert all(len(set(r["neighbours"]))==8 and min(r["neighbours"])>=0 and
               max(r["neighbours"])<9048 for r in end)
    assert sum(p["n"] for p in cost["parts"])==9048+924*len(ARMS)
    assert all(set(r)=={"index","step","target",*ARMS,"accepted" if r["step"]<7 else "neighbours"}
               for r in rows)
    agreement=[sum(train[r["neighbours"][j]]["target"]==r["target"] for r in end)
               for j in range(8)]
    hist=arrival(train,tables,ARMS)
    out=choices(end,*tables[-2:],ARMS,PAIRS,580)
    gates={k:all(out[k]["diff"][p][1]>0 for p in ("evidence-frozen","evidence-hard"))
           for k in ("fine","joint")}
    gates.update({k:out[k]["diff"]["evidence-frozen"][1]>=-.01 for k in ("changed","retained")})
    return dict(summary=out,nearest=agreement,history=hist,passed=gates)


def offline(folder,fn,prepare_fn=prepare):
    p=folder/"recorded"
    if sys.argv[1:]==["replay"]:
        rows=list(map(json.loads,(p/"decisions.jsonl").read_text().splitlines()))
        d=json.loads((p/"summary.json").read_text())
        out=dict(fn(rows,d["cost"]),cost=d["cost"])
        assert d==json.loads(json.dumps(out))
    else:
        assert len(sys.argv)==1
        rows,cost=prepare_fn(folder)
        out=dict(fn(rows,cost),cost=cost)
        p.mkdir(exist_ok=True)
        (p/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
        (p/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    print("checked",len(rows),out["passed"])


if __name__=="__main__":
    offline(HERE,score)
