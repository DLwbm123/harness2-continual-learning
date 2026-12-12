"""Only this side links arrivals to their hidden task, destination and exact intent."""
from plan86 import stage,HERE,ARMS,EXTRA,PREVIOUS,SEEDS,SCENES,COVER
from ledger86 import Ledger,tables,accumulate,results
from material import labels,make
from collections import Counter
import sys
import json
sys.path.insert(0,str(stage(53)))
from analysislib import interval,save_or_check


def pass_rules(s,scene):
    def lo(g,a):
        return s[g]["diff"]["union-"+a][1]
    primary=(lo("fresh","frozen")>=-.01 and all(lo("repeat",a)>0 for a in ("frozen","shared","mixture")))
    minority=None
    if scene=="pure":
        primary=primary and lo("repeat","old_local")>=-.01
    else:
        primary=primary and all(lo("repeat",a)>0 for a in ("old_local","pooled"))
        minority=all(lo("other",a)>=-.01 for a in ("shared","mixture"))
    return dict(primary=primary,minority=minority,
                **{a:lo("repeat",a)>0 for a in ("every","mass","weighted")},
                **{a:lo("third",a)>0 for a in ("initial","oldwrite")})


def one(it,old,trace,world,seed,y,tab,expected):
    stream,names,cohort,maps=make(y,seed,SCENES[world])
    ledger=Ledger(77,COVER)
    all_steps=[]
    equal=Counter()
    for t,(b,note) in enumerate(zip(stream,trace,strict=True)):
        ledger.start()
        count=Counter()
        right=Counter()
        sub=Counter()
        before,after=maps[t:t+2]
        if seed==SEEDS[0] and t:
            expected[f"check_{world}_{t}"]=len(b["ids"])
        for idx in b["ids"]:
            u,i,time,n,*values=next(it)
            a,c,q,j,*cmp=next(old)
            assert (u,i,time,n)==(a,c,q,j)==(world,seed,t,idx)
            assert len(values)==len(ARMS)+5
            pred=values[:len(ARMS)]
            key,mass,oldkey,where,ref=values[-5:]
            assert all(type(r)==int and 0<=r<77 for r in pred)
            p=dict(zip(ARMS,pred,strict=True))
            equal.update({arm:int(p[arm]==cmp[h]) for h,arm in enumerate(PREVIOUS)})
            z=p["frozen"]
            assert (key,mass)==ledger.step(z)
            if key<0:
                assert all(p[h]==z for h in EXTRA if h!="oldwrite")
            elif not key:
                assert all(p[h]==p["global"] for h in ("initial","union"))
            if oldkey<=0:
                assert p["oldwrite"]==p["global" if oldkey==0 else "frozen"]
            if seed==SEEDS[0]:
                assert 0<=ref<77
                count.update(check=1,equal=int(ref==p["union"]),active=int(key>=0),
                             equal_active=int(key>=0 and ref==p["union"]))
            else:
                assert ref==-1
            target=y[idx]
            source=cohort[target]
            extra=source!=names[t]
            count.update(ledger.examine(z,where,key,source))
            values=[int((before[g],after[g])==(before[target],after[target])) for g in pred]
            exact=[int(g==target) for g in pred]
            groups=["joint","fresh" if t<7 else "repeat"]
            if t>=7:
                groups.extend(["other" if extra else "main","third" if t>=14 else "second"])
                accumulate(tab,"fine_repeat",target,exact)
            for g in groups:
                accumulate(tab,g,target,values)
            accumulate(tab,"fine",target,exact)
            count.update(n=1,minority=int(extra))
            good=dict(zip(ARMS,values))
            right.update(good)
            if extra:
                sub.update(good)
        count.update(ledger.finish(key,note))
        all_steps.append(dict(count=count,correct=right,other=sub))
    return dict(seed=seed,groups=all_steps,match=equal)


def merge(records,batches):
    out={a:Counter() for a in ("count","correct","other")}
    for r in records:
        for b in batches:
            for a in out:
                out[a].update(r["groups"][b][a])
    return out


def score(rows,cost):
    it=iter(rows)
    old=map(json.loads,(stage(84)/"recorded"/"decisions.jsonl").read_text().splitlines())
    traces=iter(cost["streams"])
    expected={}
    y=labels()
    worlds={}
    for world,scene in enumerate(SCENES):
        tab=tables(ARMS)
        runs=[one(it,old,next(traces),world,i,y,tab,expected) for i in SEEDS]
        summary=results(tab,ARMS,840,interval)
        matched={a:sum(r["match"][a] for r in runs) for a in PREVIOUS}
        visits=[merge(runs,range(t,t+7)) for t in range(0,21,7)]
        count=merge(runs,range(21))["count"]
        assert count["n"]==len(y)*len(SEEDS) and count["check"]==len(y)
        passed=pass_rules(summary,scene)
        passed["fidelity"]=min(matched.values())>=.99*count["n"] and count["equal"]>=.99*count["check"]
        direction=Counter()
        for r in runs:
            a=merge([r],range(7,21))["correct"]
            direction.update({h:int(a["union"]>a[h]) for h in ARMS[:-1]})
        worlds[scene]=dict(passed=passed,summary=summary,controls=matched,visits=visits,
                           direction=direction,runs=runs)
    assert next(it,None) is None and next(old,None) is None and next(traces,None) is None
    assert len(cost["parts"])==len(expected) and {q["name"]:q["n"] for q in cost["parts"]}==expected
    ok=all(w["passed"]["fidelity"] for w in worlds.values())
    primary=all(w["passed"]["primary"] and w["passed"]["minority"] is not False for w in worlds.values())
    return dict(worlds=worlds,passed=dict(fidelity=ok,primary=ok and primary))


if __name__=="__main__":
    save_or_check(HERE,score)
