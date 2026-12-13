"""Reconstruct the cumulative and instantaneous triggers and score full paired arrivals."""
from rules90 import HERE,stage,SEEDS,SCENES,N,K,ARMS,scope,partial
from case87 import ARMS as OLD,COVER
from ledger86 import tables,accumulate,Ledger,results
from material87 import targets,order,DOMAIN
from collections import Counter,defaultdict
import sys
import json
sys.path.insert(0,str(stage(53)))
from analysislib import interval,save_or_check


def one(it,old,trace,k,seed,y,tab,fine,expected):
    scene=SCENES[k]
    plan,names,versions=order(y,seed,scene)
    cases=defaultdict(Counter)
    ledger=Ledger(K,COVER)
    codes=[]
    for t,(batch,info) in enumerate(zip(plan["batches"],trace,strict=True)):
        ids=batch["ids"]
        expected[f"input_{k}_{seed}_{t}"]=len(ids)
        if seed==SEEDS[0] and t:
            expected[f"check_{k}_{t}"]=len(ids)
        events=[next(it) for i in ids]
        raw=[v[4] for v in events]
        ledger.start()
        base=[ledger.step(a)[0] for a in raw]
        eager,admitted=partial(raw,base,codes)
        pre,post=versions[t:t+2]
        for i,r,j,a,b,c in zip(ids,events,raw,base,eager,admitted,strict=True):
            ref=next(old)
            assert r[:4]==[k,seed,t,i] and ref[:5]==[k,seed,t,-1,i]
            assert len(r)==4+len(ARMS)+5 and r[-5:-2]==[a,b,c]
            pred=r[4:-5]
            assert all(type(v)==int and 0<=v<K for v in pred)
            choices=dict(zip(ARMS,pred,strict=True))
            assert j==choices["frozen"]
            same=choices["original"]==ref[5+OLD.index("union")]
            if a<0:
                assert choices["slow"]==choices["original"]==choices["initial"]==j
            if b<0:
                assert choices["instant"]==j
            if c<0:
                assert all(choices[label]==j for label in ("fast","shared","nearest","both","fallback"))
            where=int(r[-2])
            if seed==SEEDS[0]:
                assert 0<=r[-1]<K
            else:
                assert r[-1]==-1
            target=y[i]
            group=DOMAIN[target]
            extra=group!=names[t]
            ledger.examine(j,where,a,group)
            decision=[int((pre[v],post[v])==(pre[target],post[target])) for v in pred]
            exact=[int(v==target) for v in pred]
            new=t<10 and not extra
            keys=["joint","fresh" if new else "repeat"]
            if t>=10:
                keys.extend(["late","second" if t<20 else "third"])
                if scene=="pair":
                    keys.append("other" if extra else "main")
            elif t and scene=="overlap":
                keys.append("early" if extra else "new_context")
            for key in keys:
                accumulate(tab,key,group,decision)
                accumulate(fine,key,target,decision)
                if key in ("joint","fresh","repeat","early","new_context","second","third","late"):
                    accumulate(tab,"exact_"+key,group,exact)
                q=cases[key]
                q.update(n=1,old=int(a>=0),now=int(c>=0),ungated=int(b>=0),
                         reproduced=int(same),raw=int(ref[5]==j),write=int(where==ref[-2]),
                         selected=int(a==ref[-5]),check=int(r[-1]>=0),
                         equal=int(r[-1]>=0 and r[-1]==choices["both"]))
                good=dict(zip(ARMS,decision))
                q.update(rescued=int(good["both"]>good["original"]),
                         harmed=int(good["both"]<good["original"]))
        ledger.finish(base[-1],info)
        assert len(info["counts"])==len(ledger.hist)==len(info["proposals"])
        assert all(sum(a)==sum(h) for a,h in zip(info["counts"],ledger.hist,strict=True))
        codes=[scope(c) for c in info["counts"]]
        assert codes==info["support"]
    return dict(seed=seed,events=cases)


def acceptance(s,scene):
    def lo(g,a):
        return s[g]["diff"]["both-"+a][1]
    if scene=="overlap":
        a=lo("new_context","frozen")>=-.01
        b=all(lo("early",name)>0 for name in ("frozen","original"))
        c=lo("late","original")>=-.01
        return dict(primary=a and b and c,new=a,early=b,late=c,admission=lo("early","slow")>0,
                    cumulative=lo("new_context","instant")>0)
    protect=all(lo(g,"original")>=-.01 for g in ("fresh","repeat"))
    enhanced=scene=="solo" or all(lo(g,"original")>0 for g in ("second","repeat"))
    return dict(primary=protect and enhanced,protected=protect,
                parameter=all(lo("repeat",a)>0 for a in ("shared","nearest")),
                revision=all(lo("second",a)>0 for a in ("fast","fallback")),
                cumulative=lo("fresh","instant")>0)


def score(rows,cost):
    y=targets()
    it=iter(rows)
    old=(r for r in map(json.loads,(stage(87)/"recorded"/"decisions.jsonl").open()) if r[3]<0)
    traces=iter(cost["traces"])
    expected={}
    worlds={}
    for k,scene in enumerate(SCENES):
        tab,fine=tables(ARMS),tables(ARMS)
        records=[one(it,old,next(traces),k,s,y,tab,fine,expected) for s in SEEDS]
        combined=defaultdict(Counter)
        for r in records:
            for name,value in r["events"].items():
                combined[name].update(value)
        total=combined["joint"]
        assert total["n"]==len(SEEDS)*N and total["check"]==N
        summary=results(tab,ARMS,900,interval,"both")
        sensitivity=results(fine,ARMS,900,interval,"both")
        gate=acceptance(summary,scene)
        gate["fidelity"]=total["equal"]>=.99*N and total["reproduced"]>=.99*total["n"]
        worlds[scene]=dict(summary=summary,sensitivity=sensitivity,events=combined,
                           records=records,passed=gate)
    assert next(it,None) is None and next(old,None) is None and next(traces,None) is None
    assert expected=={p["name"]:p["n"] for p in cost["parts"]} and len(expected)==len(cost["parts"])
    ok=all(v["passed"]["fidelity"] for v in worlds.values())
    return dict(passed=dict(fidelity=ok,primary=ok and all(d["passed"]["primary"] for d in worlds.values())),
                worlds=worlds)


if __name__=="__main__":
    save_or_check(HERE,score)
