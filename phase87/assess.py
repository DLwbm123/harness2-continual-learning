"""Join the prior committed predictions with domains and target intents after process exit."""
from case87 import HERE,stage,SCENES,SEEDS,N,D,K,ARMS,COVER,TRACK,probes
from material87 import targets,order,DOMAIN
from ledger86 import Ledger,tables,accumulate,results
from collections import Counter,defaultdict
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import interval,save_or_check


def grade(s,scene):
    def lo(g,a):
        return s[g]["diff"]["union-"+a][1]
    out={}
    if scene=="overlap":
        out["new"]=lo("new_context","frozen")>=-.01
        out["early"]=all(lo("early",a)>0 for a in ("frozen","old_local"))
        out["primary"]=out["new"] and out["early"]
        focus="late"
    else:
        out["new"]=lo("fresh","frozen")>=-.01
        out["repeat"]=lo("repeat","mixture")>=-.01 and all(
            lo("repeat",a)>0 for a in ("shared","frozen"))
        out["local"]=lo("repeat","old_local")>=-.01 if scene=="solo" else lo("repeat","old_local")>0
        out["minority"]=scene=="solo" or lo("other","shared")>=-.01
        out["primary"]=all(out.values())
        focus="repeat"
    out["parameter"]=all(lo(focus,a)>0 for a in ("nearest","prior"))
    out["ablation"]={a:lo(focus,a)>0 for a in ("mass","every","weighted")}
    out["ablation"].update({a:lo("third",a)>0 for a in ("initial","oldwrite")})
    return out


def retention(records,y,names):
    detail=[]
    for j,domain in enumerate(names[:10]):
        table={}
        base,mid,end=[records[mark][j] for mark in range(3)]
        assert set(base)==set(mid)==set(end)
        for h,a in enumerate(ARMS):
            q=Counter()
            for i,b in base.items():
                m=mid[i]
                z=end[i]
                assert DOMAIN[y[i]]==domain
                init,next_,last=b[h]==y[i],m[h]==y[i],z[h]==y[i]
                q.update(n=1,immediate=int(init),later=int(next_),end=int(last),
                         gained=int(next_ and not init),lost=int(init and not next_))
            table[a]=q
        detail.append(dict(domain=domain,arms=table))
    assert sum(r["arms"]["union"]["n"] for r in detail)==D
    out={}
    for a in ARMS:
        old=Counter()
        for r in detail[:-1]:
            old.update(r["arms"][a])
        def scope(mark,targets):
            return interval({0:{r["domain"]:[r["arms"][a][mark]-r["arms"][a]["immediate"],
                              r["arms"][a]["n"]] for r in targets}},870)
        def sensitivity(mark,ids):
            z=defaultdict(lambda:[0,0])
            h=ARMS.index(a)
            for j in ids:
                for i,v in records[0][j].items():
                    z[y[i]][0]+=int(records[mark][j][i][h]==y[i])-int(v[h]==y[i])
                    z[y[i]][1]+=1
            return interval({0:dict(sorted(z.items()))},870)
        out[a]=dict(count=old,later=scope("later",detail[:-1]),end=scope("end",detail),
                    later_intent=sensitivity(1,range(9)),end_intent=sensitivity(2,range(10)))
    return dict(by_domain=detail,summary=out,passed=out["union"]["later"][1]>=-.01)


def read(it,k,seed,j,mark,idx,ledger,source):
    scene,s,t,a,i,*answer=next(it)
    assert (scene,s,t,a,i)==(k,seed,j,mark,idx)
    assert len(answer)==len(ARMS)+5
    pred=answer[:-5]
    tag,mass,alternate,write,ref=answer[-5:]
    assert all(type(z)==int and 0<=z<K for z in pred)
    p=dict(zip(ARMS,pred,strict=True))
    assert (tag,mass)==ledger.step(pred[0])
    if tag<0:
        assert all(p[h]==p["frozen"] for h in ("shared","pooled","union","initial","mass","weighted","every"))
    if tag<=0:
        assert p["union"]==p["shared"]==p["nearest"]==p["prior"]==p["initial"]
    if mark!=-1:
        assert write==ref==-1
        return pred,{},tag
    count=Counter(ledger.examine(pred[0],write,tag,source))
    if seed==SEEDS[0]:
        assert 0<=ref<K
        count.update(check=1,equal=int(ref==p["union"]),active=int(tag>=0),
                     equal_active=int(tag>=0 and ref==p["union"]))
    else:
        assert ref==-1
    return pred,count,tag


def one(it,trace,k,seed,y,tab,fine,expected):
    scene=SCENES[k]
    plan,names,versions=order(y,seed,scene)
    ledger=Ledger(K,COVER)
    steps=[]
    checks=[{} for _ in TRACK]
    for t,(b,note) in enumerate(zip(plan["batches"],trace,strict=True)):
        ledger.start()
        count=Counter()
        correct=Counter()
        rows=b["ids"]
        expected[f"input_{k}_{seed}_{t}"]=len(rows)
        if seed==SEEDS[0] and t:
            expected[f"verify_{k}_{seed}_{t}"]=len(rows)
        before,after=versions[t:t+2]
        for idx in rows:
            label=y[idx]
            source=DOMAIN[label]
            pred,c,tag=read(it,k,seed,t,-1,idx,ledger,source)
            extra=source!=names[t]
            first=t<10 and not extra
            keys=["joint","fresh" if first else "repeat"]
            if t>=10:
                keys+=["late","third" if t>=20 else "second"]
                if scene=="pair":
                    keys+=["other" if extra else "main"]
            elif scene=="overlap" and t>0:
                keys+=["early" if extra else "new_context"]
            decision=[int((before[z],after[z])==(before[label],after[label])) for z in pred]
            exact=[int(z==label) for z in pred]
            for a in keys:
                accumulate(tab,a,source,decision)
                accumulate(fine,a,label,decision)
                if a in ("joint","fresh","repeat","early","new_context","other","late"):
                    accumulate(tab,"exact_"+a,source,exact)
                    accumulate(fine,"exact_"+a,label,exact)
            count.update(c)
            count.update(n=1,minority=int(extra),engaged_new=int(first and tag>=0),
                         engaged_old=int(extra and tag>=0))
            correct.update(dict(zip(ARMS,decision)))
        count.update(ledger.finish(tag,note))
        steps.append(dict(count=count,correct=correct))
        for mark,j in probes(scene,seed,t):
            ledger.start()
            cases=plan["check"][j]
            expected[f"probe_{k}_{mark}_{j}"]=len(cases)
            out={}
            for q in cases:
                out[q]=read(it,k,seed,j,mark,q,ledger,DOMAIN[y[q]])[0]
            checks[mark][j]=out
            if mark==0 and j==9:
                checks[1][9]=out
    keep=retention(checks,y,names) if checks[0] else None
    return dict(seed=seed,steps=steps,retention=keep)


def score(rows,cost):
    it=iter(rows)
    y=targets()
    traces=iter(cost["streams"])
    expected={}
    worlds={}
    for k,scene in enumerate(SCENES):
        tab,fine=tables(ARMS),tables(ARMS)
        series=[one(it,next(traces),k,s,y,tab,fine,expected) for s in SEEDS]
        summary=results(tab,ARMS,870,interval)
        sensitivity=results(fine,ARMS,870,interval)
        counts=[]
        for j in range(0,30,10):
            total=Counter()
            for run in series:
                for b in run["steps"][j:j+10]:
                    total.update(b["count"])
            counts.append(total)
        n=sum(z["check"] for z in counts)
        assert n==N and summary["joint"]["n"]==N*len(SEEDS)
        decision=grade(summary,scene)
        decision["fidelity"]=sum(z["equal"] for z in counts)>=n*.99
        if scene!="overlap":
            decision["retention"]=series[0]["retention"]["passed"]
        worlds[scene]=dict(summary=summary,sensitivity=sensitivity,passed=decision,
                           series=series,visits=counts)
    assert next(it,None) is None and next(traces,None) is None
    assert len(expected)==len(cost["parts"]) and {q["name"]:q["n"] for q in cost["parts"]}==expected
    tech=all(s["passed"]["fidelity"] for s in worlds.values())
    return dict(worlds=worlds,passed=dict(fidelity=tech,**{a:tech and s["passed"]["primary"] for a,s in worlds.items()}))


if __name__=="__main__":
    save_or_check(HERE,score)
