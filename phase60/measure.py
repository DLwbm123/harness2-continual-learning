from pathlib import Path
import sys
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from analysis58 import offline,check,choices,arrival

ARMS=("frozen","vote","residual","fixed","current","revise","full")
PAIRS=(("fixed","residual"),("revise","fixed"),("revise","current"),("revise","full"),
       ("revise","vote"),("fixed","vote"),("full","vote"),("current","vote"),("revise","frozen"))


def retention(end,arms):
    def keep(r,a):
        return r[a]==r["target"]
    gain=[r for r in end if keep(r,"vote") and not keep(r,"frozen")]
    loss=[r for r in end if not keep(r,"vote") and keep(r,"frozen")]
    return {a:dict(fixed=sum(keep(r,a) and not keep(r,"frozen") for r in end),
                   harmed=sum(not keep(r,a) and keep(r,"frozen") for r in end),
                   kept_gain=sum(keep(r,a) for r in gain),undone_loss=sum(keep(r,a) for r in loss))
            for a in arms}


def diagnostics(train,tables,cost):
    changes=Counter()
    stats=Counter()
    for r in train:
        t=r["step"]
        assert set(r)=={"index","target","step","edits","early","latest",*ARMS}
        assert len(r["edits"])==7-t
        table=tables[t]
        y=r["target"]
        def add(k,i):
            if i!=-1:
                assert 0<=i<77 and table[i]==table[y]
                stats[k]+=1
                stats[k+"-correct"]+=int(i==y)
        past=-1
        seen=False
        for j,i in enumerate(r["edits"],t):
            if j<2:
                assert i==-1
            add("round"+str(j),i)
            if past==-1 and i!=-1:
                add("restore" if seen else "first",i)
                changes[j,"installed"]+=1
            elif past!=-1 and i==-1:
                add("retract",past)
                changes[j,"withdrawn"]+=1
            elif past!=i:
                add("before",past)
                add("after",i)
                changes[j,"changed"]+=1
            seen|=i!=-1
            past=i
        assert r["early"]!=-1 and r["latest"]!=-1
        assert past==-1 or past==r["latest"]
        add("current",r["early"])
        add("full",r["latest"])
    assert len(cost["updates"])==7
    for j,u in enumerate(cost["updates"]):
        for k in ("installed","withdrawn","changed"):
            assert u["revise"][k]==changes[j,k]
        assert u["revise"]["active"]==stats["round"+str(j)]
    assert cost["updates"][-1]["fixed"]["active"]==stats["first"]
    return dict(stats)


def score(rows,cost):
    tables=check(rows,cost,ARMS)
    train,end=rows[:9048],rows[9048:]
    assert len(end)==924 and set(Counter(r["target"] for r in end).values())=={12}
    assert sum(p["n"] for p in cost["parts"])==9048+len(end)*len(ARMS)
    assert all(set(r)=={"index","target","step",*ARMS} for r in end)
    assert max(cost["check"].values())<2.e-5
    hist=arrival(train,tables,ARMS)
    out=choices(end,*tables[-2:],ARMS,PAIRS,600)
    d=out["joint"]["diff"]
    gates=dict(fixed=d["fixed-residual"][1]>0,
               revise=all(d["revise-"+a][1]>0 for a in ("fixed","current","full")),
               standalone=all(out[k]["diff"]["revise-vote"][1]>=-.01 for k in ("joint","changed","retained")))
    return dict(summary=out,passed=gates,history=hist,quality=diagnostics(train,tables,cost),
                retention=retention(end,ARMS))


if __name__=="__main__":
    offline(HERE,score)
