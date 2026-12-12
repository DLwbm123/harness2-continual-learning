"""The only component that sees chronological cohort identities and held-out answers."""
from order import ROOT,HERE,plans
import sys
from collections import Counter
from statistics import mean
from analysis58 import offline,stats
from analysislib import interval

ROUTES=("switch","adaptive","median")
ARMS=("frozen","vote","full","anchor","mutual",*ROUTES)
PAIRS=tuple(("adaptive",a) for a in ARMS if a!="adaptive")+(("full","frozen"),("mutual","full"),
        ("switch","full"),("anchor","full"))


def flag(p,y,t,tables,first):
    old,new=tables[t:t+2]
    result=dict(site=first[y],stratum=0,stage=t,changed=old[y]!=new[y],
                fine={a:p[a]==y for a in ARMS},old={a:old[p[a]]==old[y] for a in ARMS},
                new={a:new[p[a]]==new[y] for a in ARMS},
                joint={a:(old[p[a]],new[p[a]])==(old[y],new[y]) for a in ARMS},
                used={a:p[a+"_use"] for a in ROUTES})
    return result


def evaluate(data,key="joint"):
    return stats([dict(site=r["site"],stratum=0,**r[key]) for r in data],ARMS,PAIRS,650)


def counts(rows):
    rec=dict(n=len(rows))
    for key in ("fine","joint","used"):
        rec[key]={a:sum(i[key][a] for i in rows) for a in (ROUTES if key=="used" else ARMS)}
    return rec


def development(end,tables,first,again):
    series=[]
    for t in range(14):
        step=[flag(r["attempts"][t],r["target"],t,tables,first) for r in end]
        series.append(dict(all=counts(step),seen=counts([r for r in step if r["site"]<=t]),
               novel=counts([r for r in step if r["site"]>t]),
               introduced=counts([r for r in step if r["site"]==t])))
    def select(key):
        rows=[]
        for r in end:
            y=r["target"]
            t=dict(after=first[y],before_return=again[y]-1,returned=again[y],last=13)[key]
            rows.append(flag(r["attempts"][t],y,t,tables,first))
        return rows
    frames={k:select(k) for k in ("after","before_return","returned","last")}
    change={}
    for when in ("before_return","returned","last"):
        change[when]={}
        for a in ARMS:
            buckets={i:[0,0] for i in range(7)}
            for r,p in zip(frames["after"],frames[when],strict=True):
                g=buckets[r["site"]]
                g[0]+=int(p["fine"][a])-int(r["fine"][a])
                g[1]+=1
            change[when][a]=interval({0:buckets},650)
    return dict(series=series,points={k:counts(x) for k,x in frames.items()},
                bwt=change,final=evaluate(frames["last"]))


def check(rows,cost):
    train,end=rows[:9048],rows[9048:]
    assert len({r["index"] for r in rows})==len(rows)==9972
    assert set(Counter(r["target"] for r in end).values())=={12}
    assert all(0<=r["target"]<77 for r in rows)
    assert all(set(r)=={"index","step","target","attempts"} and r["step"]==14 and len(r["attempts"])==14 for r in end)
    tables=plans(650,15)
    def verify(r,other):
        assert set(r)=={*ARMS,*(a+"_use" for a in ROUTES),*other}
        assert all(type(r[a])==int and 0<=r[a]<77 for a in ARMS)
        for a in ROUTES:
            assert type(r[a+"_use"])==bool
            expected=("full" if a=="switch" else "mutual") if r[a+"_use"] else "frozen"
            assert r[a]==r[expected]
    assert all(r["step"]<=s["step"] for r,s in zip(train,train[1:]))
    expected={}
    first,again={},{}
    for t in range(14):
        block=[r for r in train if r["step"]==t]
        cohort=Counter(r["target"] for r in block)
        assert len(cohort)==11
        for y in cohort:
            if t<7:
                assert y not in first
                first[y]=t
            else:
                assert y not in again
                again[y]=t
        if t>=7:
            assert len({first[y] for y in cohort})==1
        for a in ARMS:
            if t or a=="frozen":
                expected[f"history{t}_{a}"]=len(block)
            expected[f"dev{t}_{a}"]=len(end)
    assert len(first)==len(again)==77
    assert len(cost["parts"])==len(expected) and {p["name"]:p["n"] for p in cost["parts"]}==expected
    assert max(cost["check"].values())<2.e-5
    for r in end:
        for p in r["attempts"]:
            verify(p,set())
    writes=[{a:0 for a in ("anchor","full","mutual")} for _ in range(14)]
    for r in train:
        verify(r,{"index","target","step","changes"})
        y=r["target"]
        t=r["step"]
        assert 0<=t<14 and len(r["changes"])==14-t
        if not t:
            assert len({r[a] for a in ARMS})==1
        prev=[-1]*3
        for j,c in enumerate(r["changes"],t):
            assert len(c)==4 and 0<=c[-1]<=8
            assert all(0<=i<77 and tables[t][y]==tables[t][i] for i in c[:3])
            assert c[0]==r["changes"][0][0]
            if not c[3]:
                assert c[0]==c[2]
            for a,old,new in zip(("anchor","full","mutual"),prev,c[:3],strict=True):
                writes[j][a]+=int(old!=new)
            prev=c[:3]
    assert len(cost["updates"])==14
    for expected,updates in zip(writes,cost["updates"],strict=True):
        for a,n in expected.items():
            assert n==updates[a]["installed"]+updates[a]["changed"]
    return tables,first,again


def target_quality(train):
    out={}
    for key,where in (("initial",0),("final",-1)):
        out[key]=dict(n=len(train),unmatched=sum(r["changes"][where][3]==0 for r in train))
        for i,a in enumerate(("anchor","full","mutual")):
            out[key][a]=sum(r["changes"][where][i]==r["target"] for r in train)
    return out


def score(rows,cost):
    tables,first,again=check(rows,cost)
    train,end=rows[:9048],rows[9048:]
    arrival=[flag(r,r["target"],r["step"],tables,first) for r in train]
    out={k:evaluate(arrival,k) for k in ("fine","joint","old","new")}
    for k,subset in (("fresh",[r for r in arrival if r["stage"]<7]),
                     ("return",[r for r in arrival if r["stage"]>=7]),
                     ("changed",[r for r in arrival if r["changed"]]),
                     ("retained",[r for r in arrival if not r["changed"]])):
        out[k]=evaluate(subset)
        out[k+"_fine"]=evaluate(subset,"fine")
    history=[counts([r for r in arrival if r["stage"]==t]) for t in range(14)]
    for h in history:
        h["correct"]=h["joint"]
    d=out["joint"]["diff"]
    gates=dict(fresh=out["fresh"]["diff"]["adaptive-frozen"][1]>=-.01,
               returning=out["return"]["diff"]["adaptive-frozen"][1]>0,
               overall=all(d["adaptive-"+a][1]>0 for a in ("vote","full")))
    gates.update({"benefit_over_"+a:d["adaptive-"+a][1]>0 for a in ("mutual","switch","median")})
    return dict(summary=out,history=history,passed=gates,dev=development(end,tables,first,again),
                quality=target_quality(train))


if __name__=="__main__":
    offline(HERE,score)
