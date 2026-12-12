"""Replay both per-version changes and final paired accuracy without training inputs."""
from pathlib import Path
import sys
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase60"))
import importlib.util
spec=importlib.util.spec_from_file_location('previous',ROOT/'phase60'/'measure.py')
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
retention=previous.retention
from analysis58 import offline,check,choices,arrival

PATCH=("all","margin","gap","separate")
ARMS=("frozen","vote","immediate",*PATCH)
PAIRS=tuple(("separate",a) for a in ARMS[:-1])+(("all","immediate"),("margin","immediate"),("gap","immediate"))


def quality(train,tables,cost):
    out={a:Counter() for a in PATCH}
    versions=[{a:Counter() for a in PATCH} for _ in range(7)]
    for r in train:
        assert set(r)=={"step","index","target","early","revisions",*ARMS}
        t=r["step"]
        y=r["target"]
        b=r["early"]
        assert len(r["revisions"])==7-t and 0<=b<77 and tables[t][b]==tables[t][y]
        old=[b]*4
        for j,edits in enumerate(r["revisions"],t):
            assert len(edits)==4
            assert all(0<=x<77 and tables[t][x]==tables[t][y] for x in edits)
            assert all(x in (edits[0],b) for x in edits)
            if edits[-1]!=b:
                assert edits[-2]==edits[-1]
            if j==t:
                assert all(x==b for x in edits)
            for a,i,h in zip(PATCH,edits,old,strict=True):
                vals=versions[j][a]
                vals["updated"]+=int(h!=i)
                vals["restored"]+=int(i==b and h!=i)
                vals["active"]+=int(i!=b)
            old=edits
        for a,i in zip(PATCH,old,strict=True):
            out[a]["correct"]+=int(i==y)
            out[a]["fix"]+=int(i==y and b!=y)
            out[a]["loss"]+=int(i!=y and b==y)
            out[a]["changed"]+=int(i!=b)
    assert len(cost["updates"])==7
    for a,b in zip(versions,cost["updates"],strict=True):
        assert {k:dict(v) for k,v in a.items()}==b
    return {k:dict(v) for k,v in out.items()}


def score(rows,cost):
    tables=check(rows,cost,ARMS)
    train,end=rows[:9048],rows[9048:]
    assert len(end)==924 and set(Counter(r["target"] for r in end).values())=={12}
    assert sum(p["n"] for p in cost["parts"])==len(end)*len(ARMS)
    assert all(set(r)=={"index","target","step",*ARMS} for r in end)
    assert cost["check"]<5.e-4
    hist=arrival(train,tables,ARMS)
    out=choices(end,*tables[-2:],ARMS,PAIRS,610)
    diff=out["joint"]["diff"]
    gain=sum(r["correct"]["separate"]-r["correct"]["immediate"] for r in hist)
    gates=dict(primary=gain>0 and all(diff["separate-"+a][1]>0 for a in ("immediate","all")),
               diversity=diff["separate-gap"][1]>0,
               standalone=all(out[k]["diff"]["separate-vote"][1]>=-.01 for k in ("joint","changed","retained")))
    return dict(summary=out,history=hist,passed=gates,quality=quality(train,tables,cost),
                retention=retention(end,ARMS))


if __name__=="__main__":
    offline(HERE,score)
