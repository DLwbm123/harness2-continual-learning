from pathlib import Path
import sys
import random
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from analysis58 import offline,check,choices,arrival

ARMS=("frozen","vote","shared","frequent","random","gain","positive","slot","nonlinear")
PAIRS=tuple(("gain",a) for a in ARMS if a!="gain")+(("positive","shared"),("shared","vote"),
        ("nonlinear","shared"),("slot","shared"),("frequent","shared"))


def inspect(cost):
    order=list(range(128))
    random.Random(621).shuffle(order)
    assert len(cost["updates"])==7
    overlap=[]
    for update in cost["updates"]:
        scores={int(k):v for k,v in update["scores"].items()}
        assert len(scores)==update["eligible"]>=4 and all(x[0]>=32 and abs(x[1])<=x[2] for x in scores.values())
        f=sorted(scores,key=lambda e:(-scores[e][0],e))
        g=sorted(f,key=lambda e:-scores[e][1])[:4]
        chosen=update["ids"]
        assert f[:4]==chosen["frequent"] and g==chosen["gain"]
        assert [e for e in g if scores[e][1]>0]==chosen["positive"]
        assert [e for e in order if e in scores][:4]==chosen["random"]
        assert all(v==len(chosen.get(k,range(4)))*768*77 for k,v in update["params"].items())
        overlap.append(len(set(g)&set(f[:4])))
    return overlap


def score(rows,cost):
    tables=check(rows,cost,ARMS)
    train,end=rows[:9048],rows[9048:]
    assert len(end)==924 and set(Counter(r["target"] for r in end).values())=={12}
    assert sum(p["n"] for p in cost["parts"])==9048+len(end)*len(ARMS)
    assert all(set(r)=={"index","target","step",*ARMS} for r in end)
    for r in train:
        assert set(r)=={"index","target","step","early",*ARMS}
        table=tables[r["step"]]
        assert 0<=r["early"]<77 and table[r["early"]]==table[r["target"]]
    hist=arrival(train,tables,ARMS)
    out=choices(end,*tables[-2:],ARMS,PAIRS,620)
    diff=out["joint"]["diff"]
    gain=sum(r["correct"]["gain"]-r["correct"]["shared"] for r in hist)
    gates=dict(benefit=all(diff["gain-"+a][1]>0 for a in ("shared","frequent","random","slot","nonlinear")),
               protection=all(out[k]["diff"]["gain-shared"][1]>=-.01 for k in ("changed","retained")),
               stream=gain>=0)
    def correct(r,a):
        return all(t[r[a]]==t[r["target"]] for t in tables[-2:])
    losses={a:dict(fixed=sum(correct(r,a) and not correct(r,"shared") for r in end),
                   harmed=sum(not correct(r,a) and correct(r,"shared") for r in end)) for a in ARMS}
    return dict(summary=out,passed=gates,history=hist,overlap=inspect(cost),impact=losses,
                pseudo=sum(r["early"]==r["target"] for r in train))


if __name__=="__main__":
    offline(HERE,score)
