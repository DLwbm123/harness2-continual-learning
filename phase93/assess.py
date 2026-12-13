"""Validate current-only guard choices against the original address ledger and intent references."""
from policy93 import stage,HERE,older,SEEDS,LENGTHS,ARMS,STEPS,conflict
from material93 import labels,cases
from collections import Counter,defaultdict
import json
prior=older("assess")
from analysislib import interval,save_or_check
from ledger86 import tables,accumulate,results


def compare(block):
    eligible={k:v for k,v in block.items() if len(v)>=2}
    out=results(eligible,ARMS,930,interval,"global_check")
    for k,data in block.items():
        if k not in out:
            cnt=[sum(t) for t in zip(*data.values())]
            out[k]=dict(n=cnt[-1],correct=dict(zip(ARMS,cnt[:-1],strict=True)),diff={})
    return out


def evaluate(it,seed,k,ids,y,task,versions,h,counts,data,expected):
    ctx=prior.Filter(h,STEPS)
    expected[f"input_{seed}_{k}"]=len(ids)
    if seed==SEEDS[0]:
        expected[f"check_{seed}_{k}"]=len(ids)
    start=True
    events=defaultdict(Counter)
    last=None
    for j,i in enumerate(ids):
        key,s,t,index,z,all_,selected,final,mask,raw,flag,real=next(it)
        assert (k,seed,j,i)==(key,s,t,index)
        assert all(type(q)==int and 0<=q<77 for q in (z,all_,selected,final))
        pre,post,_,_=ctx.step(z)
        assert mask==pre|post
        assert raw==int(conflict(h,z,mask)) and flag==int(conflict(counts,all_,mask))
        assert final==(all_ if flag else selected)
        assert (0<=real<77) if seed==SEEDS[0] else (real==-1)
        if mask==(1<<len(h))-1:
            assert selected==all_ and raw==flag==0
        pred=[z,all_,selected,all_ if raw else selected,all_ if raw or flag else selected,
              all_ if raw and flag else selected,final]
        g=y[i]
        actual=task[g]
        if last is None or actual!=last:
            if last is not None:
                start=False
            age=0
        else:
            age+=1
        last=actual
        key="first" if start else "switch" if age==0 else "near" if age<4 else "steady"
        good=[int(all(v[q]==v[g] for v in versions)) for q in pred]
        accumulate(data,"fine",g,[int(q==g) for q in pred])
        for label in ("joint",key):
            accumulate(data,label,g,good)
            ev=events[label]
            ev.update(n=1,check=int(real>=0),same=int(real==final),global_alarm=flag,raw_alarm=raw,
                      different=int(final!=selected),rescued=int(good[-1]>good[2]),harmed=int(good[2]>good[-1]))
            ev.update(dict(zip(ARMS,good,strict=True)))
    return dict(seed=seed,events=events)


def test(x,length,ev):
    def lo(key,a):
        return x[key]["diff"].get("global_check-"+a,[0,-1,0])[1]
    ok=ev["joint"]["same"]>=.99*ev["joint"]["check"] and ev["joint"]["check"]==2748
    improve=lo("switch","adaptive")>0 and lo("switch","all")>=-.05 if length>1 else None
    whole=lo("joint","adaptive")>=-.01 and (lo("joint","all")>0 if length>=12 else lo("joint","all")>=-.01)
    raw=lo("switch","raw")>0 and lo("joint","raw")>0 if length>1 else None
    return dict(fidelity=ok,primary=bool(ok and whole and improve is not False),switch=improve,whole=whole,raw=raw)


def score(rows,cost):
    it=iter(rows)
    orig=map(json.loads,(stage(86)/"recorded"/"decisions.jsonl").open())
    y=labels()
    expected={}
    buckets={m:tables(ARMS) for m in LENGTHS}
    runs=defaultdict(list)
    assert len(cost["streams"])==len(LENGTHS)*len(SEEDS)
    for seed,note in zip(SEEDS,cost["build"],strict=True):
        history,groups,task,maps=cases(y,seed)
        h,_=prior.rebuild(it,orig,y,history,task,seed)
        assert len(h)==len(note["counts"])==note["count"]
        assert [sum(v) for v in h]==[sum(v) for v in note["counts"]]
        for k,(m,ids) in enumerate(zip(LENGTHS,groups,strict=True)):
            runs[m].append(evaluate(it,seed,k,ids,y,task,maps,h,note["counts"],buckets[m],expected))
    assert next(it,None) is None
    assert expected=={p["name"]:p["n"] for p in cost["parts"]} and len(expected)==len(cost["parts"])
    worlds={}
    for length in LENGTHS:
        events=defaultdict(Counter)
        for r in runs[length]:
            for group,count in r["events"].items():
                events[group].update(count)
        summary=compare(buckets[length])
        passed=test(summary,length,events)
        worlds[str(length)]=dict(summary=summary,events=events,orders=runs[length],passed=passed)
    checks={name:all(v["passed"][name] is not False for v in worlds.values()) for name in
            ("primary","fidelity","switch","whole","raw")}
    return dict(worlds=worlds,passed=checks)


if __name__=="__main__":
    save_or_check(HERE,score)
