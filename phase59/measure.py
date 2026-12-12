"""Score only anonymous predictions after the isolated model job exits."""
from pathlib import Path
import sys
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from analysis58 import offline,check,choices,arrival

ARMS=("frozen","vote","uniform","hard","immediate","delayed","joint")
PAIRS=(("delayed","immediate"),("delayed","hard"),("delayed","uniform"),
       ("delayed","vote"),("joint","delayed"),("joint","vote"),("vote","frozen"),
       ("immediate","hard"),("delayed","frozen"))


def quality(train):
    def count(group,key):
        return dict(n=len(group),right=sum(r[key]==r["target"] for r in group))
    out={a:count([r for r in train if r[a]>=0],a) for a in ("accepted","early","late")}
    out["on_common"]={a:count([r for r in train if r["late"]>=0],a)
                      for a in ("accepted","early","late")}
    for kind in ("written","step"):
        out[kind]=[count([r for r in train if r[kind]==t and r["late"]>=0],"late") for t in range(7)]
    out["waited"]=count([r for r in train if r["written"]>r["step"]],"late")
    return out


def score(rows,cost):
    tables=check(rows,cost,ARMS)
    train,end=rows[:9048],rows[9048:]
    assert len(end)==924 and set(Counter(r["target"] for r in end).values())=={12}
    assert sum(p["n"] for p in cost["parts"])==9048+len(end)*len(ARMS)
    for r in train:
        assert set(r)=={"index","target","step","accepted","early","late","written",*ARMS}
        t=r["step"]
        for a in ("accepted","early","late"):
            if a=="late" and r[a]==-1:
                assert r["written"]==-1
                continue
            assert 0<=r[a]<77 and tables[t][r[a]]==tables[t][r["target"]]
            if a=="late":
                assert max(t,2)<=r["written"]<7
        if t==0:
            assert r["accepted"]==r["early"] and len({r[a] for a in ARMS})==1
    assert all(set(r)=={"index","target","step","external",*ARMS}
               and type(r["external"])==bool for r in end)
    q=quality(train)
    assert len(cost["updates"])==7
    for t,update in enumerate(cost["updates"]):
        assert update["added"]==q["written"][t]["n"]
        assert update["total"]==sum(z["n"] for z in q["written"][:t+1])
    hist=arrival(train,tables,ARMS)
    out=choices(end,*tables[-2:],ARMS,PAIRS,590)
    diff=out["joint"]["diff"]
    gates=dict(delayed=all(diff["delayed-"+a][1]>0 for a in ("uniform","hard","immediate"))
               and diff["delayed-vote"][1]>=-.01,
               joint=all(diff["joint-"+a][1]>0 for a in ("delayed","vote")))
    def subgroup(flag):
        part=[r for r in end if r["external"]==flag]
        return dict(n=len(part),fine={a:sum(r[a]==r["target"] for r in part) for a in ARMS},
                    discrepancies=sum(r["joint"]!=r["vote" if flag else "delayed"] for r in part))
    return dict(summary=out,history=hist,passed=gates,quality=q,
                gate=dict(external=subgroup(True),internal=subgroup(False)))


if __name__=="__main__":
    offline(HERE,score)
