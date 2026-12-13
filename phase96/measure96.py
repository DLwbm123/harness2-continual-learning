"""Replay material lists and fixed recipient decisions without loading any model."""
from plan96 import (ARMS,MAIN,SEEDS,FEW,WORLDS,HISTORY,HISTORIES,stage,stream,world,
                    propose,chosen,lowest,deliver,Thresholds)
from material94 import labels,DOMAIN,tables,generate
from measure94 import Ledger,interval,check_id,save_or_check
from collections import Counter,defaultdict
import json

PAIRS=(("fresh","early"),("fresh","previous"),("fresh","own"),("fresh","random"),
       ("fresh","instant"),("flip","fresh"),("assigned","fresh"))


def reference(native,seeds):
    path=stage(96 if native else 94)/"recorded"/"decisions.jsonl"
    with path.open() as f:
        for line in f:
            r=json.loads(line)
            if r[0] in seeds:
                yield r


def stats(ledger,key,arms,pairs,intent=False):
    domain=ledger.w=="moving" and not intent
    clusters=defaultdict(Counter)
    for target,row in sorted(ledger.rows[key].items()):
        clusters[DOMAIN[target] if domain else target].update(row)
    total=Counter()
    for c in clusters.values():
        total.update(c)
    diff={}
    for a,b in pairs:
        units={j:[r[a]-r[b],r["n"]] for j,r in sorted(clusters.items())}
        diff[a+"-"+b]=interval({0:units},960)
    return dict(n=total["n"],clusters=len(clusters),correct={a:total[a] for a in arms},
                diff=diff,discordant=ledger.tallies[key])


def bills(seed,t,n,parts,seen,bill):
    tag=f"{seed}_{t}"
    names={tag+"_short":("trajectory",n),tag+"_long":("trajectory",n//5 if t else n)}
    for a in MAIN:
        if 2<=t<=5:
            names[tag+"_"+a+"_offer"]=(a,n//5)
        if t>=3:
            names[tag+"_"+a+"_next"]=(a,n)
    for name,(method,k) in names.items():
        assert name not in seen and parts[name]["n"]==k
        seen.add(name)
        for key in ("tokens","seconds","n"):
            bill[method][key]+=parts[name][key]


def report(ledger,key,answers,y,old,new,pairs):
    joint={a:int((old[v],new[v])==(old[y],new[y])) for a,v in answers.items()}
    ledger.add(key,y,joint,pairs)
    if not key.startswith("late"):
        ledger.add(key+"_fine",y,{a:int(v==y) for a,v in answers.items()})
        ledger.add(key+"_weak",y,{a:int(old[v]==old[y]) for a,v in answers.items()})
    return joint


def restore(block,j):
    r=block[5][j]
    return block[3][0] if r is None else r[-1]


def compare(w,gold,seeds,data,ref,steps,native,parts,seen):
    arms=MAIN if native else ARMS
    pairs=PAIRS[:1] if native else PAIRS
    ledger=Ledger(w)
    orders=[]
    usage=defaultdict(Counter)
    overlaps=Counter()
    fidelity=defaultdict(Counter)
    for seq,seed in enumerate(seeds):
        if world(seed)!=w:
            continue
        gate=Thresholds()
        route=tables(seed)
        feedback=generate(seed,gold)
        course=[]
        retained=0
        for t,ids in enumerate(stream(seed)):
            n=len(ids)
            old,new=route[t:t+2]
            k=len(old)
            rows=[next(data) for _ in ids]
            previous=[next(ref) for _ in ids]
            assert all(r[:3]==p[:3]==[seed,t,i] and len(r)==7
                       for i,r,p in zip(ids,rows,previous,strict=True))
            event=steps[seq][t]
            active=2<=t<=5
            if native:
                bills(seed,t,n,parts,seen,usage)
            own=[r[3] for r in rows]
            if not native:
                assert own==[p[3+HISTORY.index("low")][:6] for p in previous]
            for s,l,*_ in own:
                check_id(s,k)
                if l is not None:
                    check_id(l,k)
            if not t:
                assert all(r[2:]==[None,None,1,r[1]] for r in own)
            else:
                assert own==deliver([r[:4] for r in own],gate)
                assert [i for i,r in enumerate(own) if r[1] is not None]==lowest([r[2] for r in own])
            retained+=n//5 if t else n
            roles=["own"] if native else list(HISTORIES)
            assert set(event["history"])==set(roles)
            for a in roles:
                m=event["history"][a]
                assert m["retained"]==retained
                usage["history_"+a]["fit"]+=m["learn"]
            assert set(event["offers"])==((set(arms)-{"own"}) if active else set())
            for a,m in event["offers"].items():
                assert m["retained"]==retained
                usage[a]["fit"]+=m["seconds"]
                usage[a]["updates"]+=1
            note=dict(t=t,n=n,short=0,now=Counter(),future=Counter(),intersection=Counter(),changed=0)
            if active:
                if native:
                    picks={a:chosen(previous,a) for a in arms}
                    assert all(r[4] is None for r in rows)
                else:
                    hints=[r[4] for r in rows]
                    picks=propose(seed,t,[r[2] for r in own],hints)
                    for p,(g0,g1,g2,g3,y1,y2,ask) in zip(previous,hints,strict=True):
                        assert (p[3][2],p[4][2],p[3][0],int(p[3][1] is not None))==(g1,g3,y1,ask)
                        check_id(y2,k)
                        note["changed"]+=int(y1!=y2)
                        if t>=3:
                            assert g0==p[-1][1]
                        else:
                            assert g0==g2
                for j,a in enumerate(arms):
                    index=chosen(rows,a)
                    assert index==picks[a] and len(index)==n//5
                    shared=len(set(index)&set(picks["fresh"]))
                    overlaps[a]+=shared
                    note["intersection"][a]=shared
                    trace=[]
                    for r in rows:
                        assert len(r[5])==len(arms)
                        v=r[5][j]
                        if v is None:
                            trace.append([r[3][0],None,r[3][2],None])
                        else:
                            check_id(v[0],k)
                            trace.append([r[3][0],v[0],r[3][2],v[1]])
                    output=deliver(trace,gate)
                    assert [r[5][j] for r in rows]==[b[1:2]+b[3:] if b[1] is not None else None
                                                      for b in output]
                    if a=="own":
                        assert output==own
            else:
                assert all(r[4] is None and not r[5] for r in rows)
            for i,r,p in zip(ids,rows,previous,strict=True):
                y=gold[i]
                note["short"]+=int((old[r[3][0]],new[r[3][0]])==(old[y],new[y]))
                if active:
                    pred={a:restore(r,j) for j,a in enumerate(arms)}
                    note["now"].update(report(ledger,"now",pred,y,old,new,pairs))
                    if t>=4:
                        report(ledger,"late_now",pred,y,old,new,pairs)
                    if native:
                        for j,a in enumerate(arms):
                            fidelity[a]["now"]+=int(pred[a]==restore(p,j))
                            fidelity[a]["now_n"]+=1
                if t>=3:
                    pred=dict(zip(arms,r[6],strict=True))
                    for v in r[6]:
                        check_id(v,k)
                    if not native:
                        assert pred["own"]==r[3][0]
                    note["future"].update(report(ledger,"future",pred,y,old,new,pairs))
                    if t>=5:
                        report(ledger,"late_future",pred,y,old,new,pairs)
                    if native:
                        for j,a in enumerate(arms):
                            fidelity[a]["future"]+=int(pred[a]==p[6][j])
                            fidelity[a]["future_n"]+=1
                else:
                    assert not r[6]
            if t:
                gate.add([b[:4] for b in own],feedback[t])
            course.append(note)
        orders.append(dict(seed=seed,steps=course))
    keys=("now","future","now_fine","future_fine","now_weak","future_weak","late_now","late_future")
    result={key:stats(ledger,key,arms,pairs) for key in keys}
    if w=="moving":
        for key in ("now","future","late_now","late_future"):
            result[key+"_intents"]=stats(ledger,key,arms,pairs,True)
    verdict={}
    for a,b in pairs:
        key=a+"-"+b
        prefix="late_" if b=="instant" else ""
        now=result[prefix+"now"]["diff"][key][1]
        later=result[prefix+"future"]["diff"][key][1]
        verdict[key]=dict(today=now>=-.01,transfer=later>0,passed=now>=-.01 and later>0)
    if native:
        good=all(c[key]>=.99*c[key+"_n"] for c in fidelity.values() for key in ("now","future"))
        verdict["agreement"]=dict(passed=good)
    return dict(summary=result,orders=orders,overlap=overlaps,usage=usage,agreement=fidelity,passed=verdict)


def analyze(rows,cost,native,comparison=None,synthetic=None):
    assert cost["native"]==native
    seeds=tuple(cost["seeds"])
    assert seeds==(FEW if native else SEEDS)
    assert len(seeds)==len(cost["steps"]) and all(len(z)==7 for z in cost["steps"])
    it=iter(rows)
    aux=reference(native,seeds) if comparison is None else iter(comparison)
    parts={p["name"]:p for p in cost["parts"]}
    assert len(parts)==len(cost["parts"])
    seen=set()
    worlds={w:compare(w,labels(w) if synthetic is None else synthetic[w],seeds,it,aux,
                      cost["steps"],native,parts,seen) for w in WORLDS}
    assert next(it,None) is None and next(aux,None) is None and seen==set(parts)
    return dict(worlds=worlds,passed={a:all(r["passed"][a]["passed"] for r in worlds.values())
                                      for a in worlds["bank"]["passed"]})
