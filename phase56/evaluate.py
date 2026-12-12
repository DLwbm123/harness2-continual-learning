"""Expand codes after a successful native run. Validated against independent truth bits."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
from material import HERE,make,reference
from rules import read,allowed,action,ARMS,LETTERS,STATES
sys.path.insert(0,str(HERE.parent/"phase53"))
from analysislib import save_or_check,stats,interval

PAIRS=tuple(("set",a) for a in ("base","hard","uniform","raw_set"))


def expand(history,preds,arms):
    assert len(history)==len(preds) and len(preds)%2==0
    groups=[]
    for i in range(0,len(history),2):
        a,b=history[i:i+2]
        assert a.row["id"]==b.row["id"] and a.style==b.style and a.change==b.change
        judge=[]
        for v,(x,r) in enumerate(zip((a,b),preds[i:i+2])):
            assert r["id"]==x.row["id"] and r["v"]==v
            assert all(len(r[k])==1 and r[k] in LETTERS for k in arms)
            _,s,t=read(x.row["d"],x.row["site"],x.row["notice"])
            rows=[]
            for u,w in STATES:
                gold=reference(x.a,x.s,x.t,u,w)
                rows.append(dict(truth=gold,**{k:action(LETTERS.index(r[k]),s==u,t==w)==gold for k in arms}))
            assert all((all(z[k] for z in rows))==(LETTERS.index(r[k])==x.a) for k in arms)
            judge.append(rows)
        info=dict(site=a.row["id"],style=a.style,change=a.change,stratum=(a.row["d"],a.style,a.change))
        choices=[dict(shift=p["truth"]!=q["truth"],**{k:p[k] and q[k] for k in arms})
                 for p,q in zip(*judge)]
        info["versions"]=[{k:all(z[k] for z in r) for k in arms} for r in judge]
        info["records"]=choices
        info.update({k:all(p[k] for p in choices) for k in arms})
        groups.append(info)
    return groups


def record_stats(table,changed,arms,pairs,seed):
    use=[(r,[q for q in r["records"] if q["shift"]==changed]) for r in table]
    use=[(r,z) for r,z in use if z]
    n=sum(len(z) for _,z in use)
    totals={a:sum(q[a] for _,z in use for q in z) for a in arms}
    out={}
    for a,b in pairs:
        strata=defaultdict(dict)
        for r,z in use:
            strata[r["stratum"]][r["site"]]=(sum(q[a]-q[b] for q in z),len(z))
        out[a+"-"+b]=interval(strata,seed)
    return dict(n=n,correct=totals,diff=out)


def summarize(table,arms,pairs,seed):
    result=dict(all=stats(table,arms,pairs,seed))
    for name in sorted(set(r["change"] for r in table)):
        result[name]=stats([r for r in table if r["change"]==name],arms,pairs,seed)
    for i in (0,1):
        cases=[dict(site=r["site"],stratum=r["stratum"],**r["versions"][i]) for r in table]
        result["v"+str(i)]=stats(cases,arms,pairs,seed)
        result["change" if i else "same"]=record_stats(table,bool(i),arms,pairs,seed)
    result["forms"]={str(i):{a:sum(r[a] for r in table if r["style"]==i) for a in arms}
                     for i in sorted(set(r["style"] for r in table))}
    return result


def score(rows,cost):
    raw=list(make())
    assert [p["n"] for p in cost["parts"]]==[1536]*2+[3072]*6
    assert {str(k):v for k,v in Counter(sum(allowed(r.row)) for r in raw[:1536]).items()}==cost["sizes"]
    table=expand(raw[1536:],rows,ARMS)
    out=summarize(table,ARMS,PAIRS,560)
    g=out["all"]["diff"]
    return dict(summary=out,passed={a:g[a][1]>0 for a in g})


if __name__=="__main__":
    save_or_check(HERE,score)
