from pathlib import Path
import sys
from collections import Counter
import math

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from analysis58 import offline,choices,plans

MODES=("none","mean","linear","random","source","served","selected","transfer")
ARMS=("frozen","long","short",*(f"{k}_{m}" for k in ("raw","fixed") for m in MODES))
PAIRS=(tuple(("fixed_selected",a) for a in ("long","short",*(f"fixed_{k}" for k in MODES if k!="selected")))+
       tuple(("raw_selected",a) for a in ("frozen","raw_none","raw_mean","raw_served","raw_random"))+
       (("fixed_transfer","long"),("raw_transfer","frozen"),("fixed_linear","fixed_mean")))


def verify(u):
    for s,k in enumerate(("source","served")):
        expected=sorted(range(128),key=lambda i:(-u["counts"][s][i],i))[:4]
        assert expected==u["ids"][k]
    gain={int(e):v for e,v in u["gains"].items()}
    assert sorted(gain,key=lambda i:(-gain[i],i))[:4]==u["ids"]["selected"]
    assert 0<=u["covered"]<=1.00001 and 0<=u["overlap"]<=8
    for k,meta in u["profile"].items():
        assert math.isfinite(meta["mse"]) and meta["mse"]>=0
        assert 0<=meta["used"]<=924
    assert len(u["profile"])==16
    for name,n in u["params"].items():
        assert n==2048+2048*64+(2048 if name=="linear" else 3072)*64


def score(rows,cost):
    train,end=rows[:9048],rows[9048:]
    assert len(set(r["index"] for r in rows))==len(rows)==9972
    assert set(Counter(r["target"] for r in end).values())=={12}
    assert all(set(r)=={"index","step","target","frozen","raw"} for r in train)
    assert all(set(r)=={"index","step","target","attempts"} and len(r["attempts"])==3 for r in end)
    assert all(set(p)==set(ARMS) and all(type(v)==int and 0<=v<77 for v in p.values())
               for r in end for p in r["attempts"])
    assert sum(p["n"] for p in cost["parts"])==9048*2+len(end)*len(ARMS)*3
    tables=plans(580)
    assert [u["step"] for u in cost["updates"]]==[0,3,6]
    checkpoints=[]
    for j,u in enumerate(cost["updates"]):
        verify(u)
        t=u["step"]
        rec=[dict(target=r["target"],**r["attempts"][j]) for r in end]
        result=choices(rec,tables[t],tables[t+1],ARMS,PAIRS,670)
        checkpoints.append(result)
    d=checkpoints[-1]["joint"]["diff"]
    gates=dict(internal=all(d["fixed_selected-fixed_"+k][1]>0 for k in ("none","mean"))
               and d["fixed_selected-short"][1]>=-.01,
               sparse=all(d["fixed_selected-fixed_"+k][1]>0 for k in ("source","served","linear","random")))
    return dict(summary=checkpoints[-1],early=checkpoints[:-1],passed=gates)


if __name__=="__main__":
    offline(HERE,score)
