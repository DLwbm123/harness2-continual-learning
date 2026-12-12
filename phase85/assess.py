"""Replay prior-only evidence, both actual query lists and the decision made on each query."""
from plan85 import (ARMS,SEEDS,WORLDS,PLANS,Thresholds,HERE,stage,stream,quotas,world)
from material import labels,DOMAIN,tables,make
import sys
import math
from collections import Counter
sys.path.insert(0,str(stage(53)))
from analysislib import stats,save_or_check

PAIRS=tuple(("front_learned",a) for a in ARMS[:-1])+(("flat_short","initial"),
      ("front_short","initial"),("flat_learned","flat_long"),("front_long","flat_long"),
      ("flat_long","all"),("front_short","flat_short"),("flat_short","flat_long"))


def record(rules,m,n,payload,info,evidence):
    trace=[p[:4] for p in payload]
    selected=[j for j,v in enumerate(trace) if v[1] is not None]
    assert len(selected)==n
    assert all(math.isfinite(v[2]) and v[2]>=0 and ((v[1] is None and v[3] is None) or
               (type(v[1])==int and math.isfinite(v[3]) and v[3]>=0)) for v in trace)
    assert selected==sorted(sorted(range(len(trace)),key=lambda i:trace[i][2])[:n])
    answers={m+"_long":[s if l is None else l for s,l,a,b in trace],m+"_short":[v[0] for v in trace]}
    for key in ("learned","margin","net") if m=="front" else ("learned",):
        z,check=rules.select(trace,key)
        answers[m+"_"+key]=z
        if key=="learned":
            assert all(u==info[k] for k,u in check.items())
            assert z==[v[4] for v in payload]
    rules.add(trace,evidence)
    return answers


def billing(bills,parts,billed,events,name,t,q,n):
    for role,plan in bills.items():
        read=role.split("_")[0]
        event=events[read]
        if read=="all":
            limited=[(name+"_all",n)]
            assert event["retained"]==sum(q["sizes"][:t+1])
        elif not t:
            limited=[(name+"_short",n),(name+"_all",n)]
        elif read=="initial":
            limited=[(name+"_initial",n)]
            assert event["retained"]==q["sizes"][0]
        else:
            limited=[(name+"_"+read+"_short",n),(name+"_"+read+"_extra",q[read][t])]
            assert event["retained"]==sum(q[read][:t+1])
            info=event["control"]
            plan["select"]+=info["select"]
            if role.endswith("_learned"):
                plan["decision"]+=info["decide"]+info["observe"]
        for part,size in limited:
            p=parts[part]
            assert p["n"]==size
            billed.add(part)
            plan["forward"]+=p["seconds"]
            plan["tokens"]+=p["tokens"]
            plan["calls"]+=size
            if part.endswith(("_extra","_all")):
                plan["queried"]+=size
        plan["fit"]+=event["learn"]
        plan["storage"]=max(plan["storage"],event["archive"]+4*event["params"])


def compute(seed,y,it,trace,bills,billed,parts):
    groups=stream(seed)
    feedback=make(seed,y)
    route=tables(seed)
    cap=quotas(groups)
    cap["sizes"]=list(map(len,groups))
    learners={m:Thresholds() for m in PLANS}
    outcome=[]
    course=[]
    bank=world(seed)=="bank"
    for t,items in enumerate(groups):
        n=len(items)
        data=[next(it) for j in items]
        assert all(z[:3]==[seed,t,i] and len(z)==7 for z,i in zip(data,items,strict=True))
        events=trace[t]
        billing(bills,parts,billed,events,f"{seed}_{t}",t,cap,n)
        pred={"all":[v[3] for v in data],"initial":[v[4] for v in data]}
        if not t:
            for v in data:
                assert v[3]==v[4] and v[5]==v[6] and v[5][1:]==[v[3],None,None,v[3]]
            pred={a:pred["all"] for a in ARMS}
        else:
            for h,m in enumerate(PLANS):
                block=[v[5+h] for v in data]
                result=record(learners[m],m,cap[m][t],block,events[m]["control"],feedback[t])
                pred.update(result)
        assert set(pred)==set(ARMS)
        old,new=route[t:t+2]
        correct=Counter()
        for i,j in enumerate(items):
            target=y[j]
            p={a:pred[a][i] for a in ARMS}
            assert all(type(v)==int and 0<=v<len(old) for v in p.values())
            joint={a:int((old[v],new[v])==(old[target],new[target])) for a,v in p.items()}
            good={a:int(v==target) for a,v in p.items()}
            correct.update(joint)
            outcome.append(dict(site=target if bank else DOMAIN[target],intent=target,early=t<4,
                                changed=old[target]!=new[target],fine=good,joint=joint))
        course.append(dict(n=n,correct=correct,query=cap["front"][t],
                           net=learners["front"].net,discordant=learners["front"].count))
    return outcome,course


def statistics(records,field="joint",group="site"):
    return stats([dict(site=r[group],stratum=0,**r[field]) for r in records],ARMS,PAIRS,850)


def evaluate(w,it,cost,parts,billed):
    items=[]
    orders=[]
    g=labels(w)
    bills={a:Counter() for a in ARMS}
    for j,seed in enumerate(SEEDS):
        if world(seed)!=w:
            continue
        data,details=compute(seed,g,it,cost["steps"][j],bills,billed,parts)
        items.extend(data)
        orders.append(dict(seed=seed,steps=details,
            correct={a:sum(q["correct"][a] for q in details) for a in ARMS}))
    for z in bills.values():
        z["seconds"]=z["forward"]+z["fit"]+z["select"]+z["decision"]
        z["ratio"]=z["tokens"]/bills["all"]["tokens"]
    assert bills["front_learned"]["queried"]==bills["flat_learned"]["queried"]
    result={field:statistics(items,field) for field in ("joint","fine")}
    if w!="bank":
        result["sensitivity"]=statistics(items,group="intent")
    for key,opposite in (("early","late"),("changed","retained")):
        result[key]=statistics([r for r in items if r[key]])
        result[opposite]=statistics([r for r in items if not r[key]])
    diff=result["joint"]["diff"]
    info=bills["front_learned"]
    def lower(a):
        return diff["front_learned-"+a][1]
    passed=dict(main=lower("flat_long")>0 and lower("all")>=-.01 and info["ratio"]<=.45
                and info["seconds"]<bills["all"]["seconds"],allocation=lower("flat_learned")>0,
                teaching=diff["front_short-initial"][1]>0,
                **{a:lower("front_"+a)>0 for a in ("long","short","margin","net")})
    return dict(summary=result,usage=bills,orders=orders,passed=passed)


def score(rows,cost):
    it=iter(rows)
    parts={p["name"]:p for p in cost["parts"]}
    billed=set()
    assert len(cost["steps"])==len(SEEDS) and len(parts)==len(cost["parts"])
    out={w:evaluate(w,it,cost,parts,billed) for w in WORLDS}
    assert next(it,None) is None and billed==set(parts)
    return dict(worlds=out,passed={k:all(w["passed"][k] for w in out.values()) for k in out["bank"]["passed"]})


if __name__=="__main__":
    save_or_check(HERE,score)
