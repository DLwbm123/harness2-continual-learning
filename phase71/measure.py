"""Offline reference states and feedback audit. All masks use the original field order."""
from layout import HERE,ROOT,stage,DEPLOY,CHECKS,ARMS,LEARN
import sys
import json
from collections import Counter
sys.path.insert(0,str(stage(58)))
from analysis58 import offline,stats
from analysislib import interval

PAIRS=tuple(("interval",k) for k in ARMS if k!="interval")+(("short","long"),)


def prepare(folder):
    path=ROOT/"runs"/folder.name
    ref=json.loads((path/"reference.json").read_text())
    rows=list(map(json.loads,(path/"decisions.jsonl").read_text().splitlines()))
    for p,r in zip(rows,ref["rows"],strict=True):
        assert set(p)=={"step","answers"} and not set(p)&set(r)
        p.update(r)
    return rows,dict(**json.loads((path/"complete.json").read_text()),data=ref["summary"])


def decisions(rows):
    return sum(len(r["truth"])*r["n"] for r in rows)


def validate(rows,cost):
    meta=cost["data"]
    n=meta["n_train"]
    assert len(rows)==n+meta["n_dev"]==len({r["index"] for r in rows})
    assert len(cost["updates"])==7 and len(cost["rounding"])==len(CHECKS)
    dev=rows[n:]
    expected={}
    for t in range(7):
        part=rows[n*t//7:n*(t+1)//7]
        assert all(r["step"]==t for r in part)
        info=cost["updates"][t]
        lengths=[len(r["truth"])-v for r in part for v in r["last"]]
        assert info["keys"]==len(lengths) and info["width_sum"]==sum(lengths)
        assert info["skipped"]==lengths.count(0) and info["certain"]==lengths.count(1)
        for arm in ("long","short"):
            expected[f"{t}_hist_{arm}"]=decisions(part)
        if t in CHECKS:
            expected.update({f"{t}_dev_{a}":decisions(dev) for a in DEPLOY})
    assert len(expected)==len(cost["parts"]) and {p["name"]:p["n"] for p in cost["parts"]}==expected
    for r in rows:
        assert set(r)=={"index","step","service","fresh","n","truth","last","answers"}
        assert len(r["answers"])==(len(CHECKS) if r["step"]==7 else 1)
        assert 1<=len(r["truth"])<=8 and r["n"]==len(r["last"])>0
        assert all(0<=i<=len(r["truth"]) for i in r["last"])
        assert all(0<=x<2**r["n"] for x in r["truth"])
        for decision in r["answers"]:
            assert len(decision)==len(r["truth"])
            for m in decision:
                assert len(m)==len(DEPLOY) and all(type(i)==int and 0<=i<2**r["n"] for i in m)
                if not r["step"]:
                    assert len(set(m[1:]))==1
    assert all(r["step"]==7 for r in dev)
    return rows[:n],dev


def conflict(rows):
    c=Counter()
    for r in rows:
        c["dialogs"]+=1
        n=len(r["truth"])
        for j,limit in enumerate(r["last"]):
            state=[(y>>j)&1 for y in r["truth"]]
            c["keys"]+=1
            c["omitted"]+=limit==n
            c["nonmonotone"]+=int(any(a>b for a,b in zip(state,state[1:])))
            c["not_in_last"]+=1-state[-1]
            c["prior_positive"]+=int(any(state[:limit]))
            c["first_outside"]+=int(1 not in state or state.index(1)<limit)
            c["confirmed"]+=limit>0
    return dict(c)


def inspect(rows,attempt=-1):
    result=[]
    for r in rows:
        view=r["answers"][attempt]
        n=r["n"]
        key=(1<<n)-1
        info=dict(service=r["service"],fresh=r["fresh"],length=len(view),width=n)
        for a in ARMS:
            col=DEPLOY.index(a if a!="reset" else "interval")
            now=0
            event=[]
            for v,y in zip(view,r["truth"],strict=True):
                now=(0 if a=="reset" else now)|v[col]
                event.append((int(now==y),n-(now^y).bit_count(),int(now==key and y!=key),
                             int(now!=key and y==key),(y&~now).bit_count(),(now&~y).bit_count()))
            info[a]=dict(all=int(all(z[0] for z in event)),first=event[0][0],last=event[-1][0],
                         **dict(zip(("turn","key","unsafe","late","repeat","omission"),map(sum,zip(*event)))))
        result.append(info)
    return result


def counts(events):
    c={m:{a:sum(e[a][m] for e in events) for a in ARMS} for m in events[0]["long"]}
    return dict(n=len(events),turns=sum(r["length"] for r in events),
                slots=sum(r["length"]*r["width"] for r in events),**c)


def compare(events,field="all"):
    if len(set(e["service"] for e in events))<2:
        return None
    data=[dict(site=e["service"],stratum=0,**{a:e[a][field] for a in ARMS}) for e in events]
    return stats(data,ARMS,PAIRS,710)


def usage(cost):
    by={p["name"]:p for p in cost["parts"]}
    def acc(names):
        names=tuple(names)
        return {k:sum(by[v][k] for v in names) for k in ("n","tokens","seconds")}
    return dict(history={a:acc(f"{t}_hist_{a}" for t in range(7)) for a in ("long","short")},
                final={a:acc([f"6_dev_{a}"]) for a in DEPLOY})


def score(rows,cost):
    train,dev=validate(rows,cost)
    h,d=inspect(train),inspect(dev)
    out=dict(joint=compare(d),first=compare(d,"first"),last=compare(d,"last"),
             fresh=compare([r for r in d if r["fresh"]]),multiple=compare([r for r in d if r["length"]>1]),
             arrival=compare(h))
    f=out["joint"]["diff"]
    consumed=usage(cost)
    ratio=consumed["final"]["interval"]["tokens"]/consumed["final"]["long"]["tokens"]
    gates=dict(main=all(f["interval-"+a][1]>0 for a in ("short","uniform","prior"))
               and f["interval-long"][1]>=-.01 and ratio<1.,
               **{"over_"+a:f["interval-"+a][1]>0 for a in ("uncensored","self","reset")})
    history=[counts(inspect([r for r in train if r["step"]==t])) for t in range(7)]
    return dict(summary=out,history_batches=history,raw=counts(h),
                dev=[counts(inspect(dev,j)) for j in range(len(CHECKS))],
                audit=dict(train=conflict(train),dev=conflict(dev)),usage=consumed,passed=gates)


if __name__=="__main__":
    offline(HERE,score,prepare)
