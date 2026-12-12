"""Check the causal traces using observed words and assignments. Labels enter only here."""
from plan84 import stage,HERE,SCENES,SEEDS,ARMS,BRANCH
from material import labels,make
from collections import Counter,defaultdict
import math
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import interval,save_or_check

PAIRS=tuple(("mixture",a) for a in ARMS[:-1])+(("shared","old_shared"),("pooled","shared"),
          ("shared","frozen"),("old_local","frozen"))


def result(matrix):
    counts={a:sum(v[i] for v in matrix.values()) for i,a in enumerate(ARMS)}
    def diff(a,b):
        i,j=ARMS.index(a),ARMS.index(b)
        return interval({0:{k:[v[i]-v[j],v[-1]] for k,v in sorted(matrix.items())}},840)
    return dict(n=sum(v[-1] for v in matrix.values()),correct=counts,
                diff={a+"-"+b:diff(a,b) for a,b in PAIRS})


def put(table,key,label,flags):
    row=table[key][label]
    row[-1]+=1
    for j,v in enumerate(flags):
        row[j]+=v


def acceptance(s,w):
    def lo(g,a):
        return s[g]["diff"]["mixture-"+a][1]
    if w=="pure":
        primary=(lo("fresh","frozen")>=-.01 and lo("repeat","old_local")>=-.01 and
                 all(lo("repeat",a)>0 for a in ("frozen","shared")))
        minority=None
    else:
        primary=(all(lo(g,a)>0 for a in ("frozen","old_local") for g in ("repeat","joint"))
                 and all(lo("repeat",a)>0 for a in ("shared","pooled")))
        minority=all(lo("other",a)>0 for a in ("frozen","old_local")) and lo("other","shared")>=-.01
    return dict(primary=primary,minority=minority,read=lo("repeat","dominant")>0,
                write=lo("third","unsplit")>0,credit=lo("third","unmasked")>0,
                revision=lo("third","fixed")>0)


def one(it,records,k,seed,y,table,expected):
    batches,groups,cohort,versions=make(y,seed,SCENES[k])
    trace=next(records)
    assert len(trace)==len(batches)==21
    counts={a:0 for a in BRANCH}
    old_n=0
    decisions=[]
    for t,(b,info) in enumerate(zip(batches,trace,strict=True)):
        order=b["ids"]
        expected[f"input_{k}_{seed}_{t}"]=len(order)
        if seed==SEEDS[0] and t:
            expected[f"check_{k}_{t}"]=len(order)
        pre,post=versions[t:t+2]
        using={name:Counter() for name in BRANCH}
        summary=Counter()
        credited=Counter()
        other=Counter()
        for i in order:
            a,u,j,row,*v=next(it)
            assert (a,u,j,row)==(k,seed,t,i)
            pred=v[:len(ARMS)]
            old,dominant,route,unmasked,unsplit=v[len(ARMS):len(ARMS)+5]
            writes=v[-4:-1]
            ref=v[-1]
            assert len(v)==len(ARMS)+9 and len(writes)==3 and all(type(x)==int and 0<=x<77 for x in pred)
            p=dict(zip(ARMS,pred,strict=True))
            if seed==SEEDS[0]:
                assert 0<=ref<77
                summary.update(check=1,equal=int(pred[-1]==ref),check_active=int(route>=0),
                               equal_active=int(pred[-1]==ref and route>=0))
            else:
                assert ref==-1
            if t==0:
                assert len(set(pred))==1
            assert -1<=old<old_n and p["old_shared"]==p["frozen" if old<0 else "global"]
            if old<0:
                assert p["old_local"]==p["frozen"]
            assert (dominant==-1 and route==-1) or (0<dominant<=counts["mixture"] and route>=0)
            for name,r,h in zip(BRANCH,(route,unmasked,unsplit),writes,strict=True):
                assert -1<=r<=counts[name] and (r<0 or counts[name])
                if r<=0:
                    assert p[name]==p["frozen" if r<0 else "global"]
                using[name][h]+=1
            assert p["shared"]==p["frozen" if route<0 else "global"]
            if route<0:
                assert all(p[m]==p["frozen"] for m in ("fixed","dominant","pooled"))
            if route==0:
                assert p["fixed"]==p["global"]
            target=y[row]
            second=cohort[target]!=groups[t]
            fine=[int(y0==target) for y0 in pred]
            flags=[int((pre[y0],post[y0])==(pre[target],post[target])) for y0 in pred]
            subset=["joint","fresh" if t<7 else "repeat","changed" if pre[target]!=post[target] else "retained"]
            if t>=14:
                subset.append("third")
            if t>=7:
                subset.append("other" if second else "main")
            for key in subset:
                put(table,key,target,flags)
            put(table,"fine",target,fine)
            good=dict(zip(ARMS,flags,strict=True))
            credited.update(good)
            if second:
                other.update(good)
            summary.update(n=1,minority=int(second),frozen=int(route<0),shared=int(route==0),
                           local=int(route>0),other_local=int(second and route>0),
                           fixed=int(flags[-1]>flags[0]),harmed=int(flags[-1]<flags[0]))
        assert 0<=info["old"]<=old_n
        old_n+=int(info["old"]==old_n)
        for name,state in using.items():
            note=info[name]
            sizes=note["written"]
            odds=note["odds"]
            create=odds is None or odds<math.log(9.)
            assert (not t)==(odds is None)
            counts[name]+=int(create)
            assert note["n"]==counts[name]==len(sizes)-1
            assert all(0<=i<len(sizes) for i in state)
            assert sizes==[state[h] for h in range(len(sizes))]
            if create:
                assert sizes[-1]==len(order)
            elif name=="unsplit":
                assert len(state)==1 and not sizes[0]
            else:
                assert all(not size or size>=8 for size in sizes[1:])
            if name=="mixture":
                summary.update(new=int(create),only_global=sizes[0],
                               several=int(sum(int(size>0) for size in sizes[1:])>1))
        decisions.append(dict(count=summary,correct=credited,minority=other))
    return dict(seed=seed,groups=decisions)


def combine(series,group):
    result=Counter()
    correct=Counter()
    for r in series:
        for t in group:
            q=r["groups"][t]
            result.update(q["count"])
            correct.update(q["correct"])
    return dict(count=result,correct=correct)


def score(rows,cost):
    it=iter(rows)
    stream=iter(cost["streams"])
    expected={}
    y=labels()
    scenes={}
    for k,w in enumerate(SCENES):
        tab=defaultdict(lambda:defaultdict(lambda:[0]*(1+len(ARMS))))
        series=[one(it,stream,k,seed,y,tab,expected) for seed in SEEDS]
        summary={key:result(v) for key,v in tab.items()}
        flow=[combine(series,range(i,i+7)) for i in range(0,21,7)]
        count=combine(series,range(21))["count"]
        assert count["check"]==9048 and summary["joint"]["n"]==9048*len(SEEDS)
        passes=acceptance(summary,w)
        passes["fidelity"]=count["equal"]>=.99*count["check"]
        direction=Counter()
        for event in series:
            z=combine([event],range(7,21))["correct"]
            direction.update({a:int(z["mixture"]>z[a]) for a in ARMS[:-1]})
        scenes[w]=dict(passed=passes,summary=summary,visits=flow,series=series,direction=direction)
    assert next(it,None) is None and next(stream,None) is None
    assert len(cost["parts"])==len(expected) and {c["name"]:c["n"] for c in cost["parts"]}==expected
    assert 0<cost["cached_bytes"]<1_900_000_000
    ok=all(d["passed"]["fidelity"] for d in scenes.values())
    return dict(worlds=scenes,passed=dict(fidelity=ok,primary=ok and all(d["passed"]["primary"]
                 and d["passed"]["minority"] is not False for d in scenes.values())))


if __name__=="__main__":
    save_or_check(HERE,score)
