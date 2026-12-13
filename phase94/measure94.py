"""Verify every selection from past receipts, then score complete order-matched pairs."""
from plan94 import (ARMS,ACTIVE,DELAYED,Planner,Thresholds,WORLDS,SEEDS,FEW,PAIRS,
                    GROUPS,stage,stream,world,schedule,deliver)
from material94 import labels,DOMAIN,tables,generate
import json
import sys
import math
from collections import Counter,defaultdict
sys.path.insert(1,str(stage(53)))
from analysislib import interval,save_or_check

GRID=("initial","controller","readout","both")
TEACH=("complete","adopted","native")
PAIRS_GRID=(("both","readout"),("both","controller"),("readout","initial"),("controller","initial"),
            ("both","initial"))


def counts(a,b):
    return (int(a>b),int(a<b))


def check_id(z,k):
    assert type(z)==int and 0<=z<k


class Ledger:
    """Store integer counts by intent before combining them into paired clusters."""
    def __init__(self,w):
        self.w=w
        self.rows=defaultdict(lambda:defaultdict(Counter))
        self.tallies=defaultdict(Counter)

    def add(self,key,target,pred,pairs=()):
        self.rows[key][target].update(dict(n=1,**pred))
        for a,b in pairs:
            if pred[a]!=pred[b]:
                self.tallies[key][a+"-"+b+("_win" if pred[a] else "_loss")]+=1

    def metrics(self,key,names,pairs,by_intent=False):
        rows=self.rows[key]
        if not rows:
            return dict(n=0)
        clusters=defaultdict(Counter)
        for target,row in sorted(rows.items()):
            site=target if self.w=="bank" or by_intent else DOMAIN[target]
            clusters[site].update(row)
        total=Counter()
        for c in clusters.values():
            total.update(c)
        def estimate(a,b):
            sample={i:[c[a]-c[b],c["n"]] for i,c in sorted(clusters.items())}
            return interval({0:sample},940) if len(sample)>=2 else [(total[a]-total[b])/total["n"],None,None]
        diff={a+"-"+b:estimate(a,b) for a,b in pairs}
        if names==GRID:
            for c in clusters.values():
                c["diagonal"]=c["both"]+c["initial"]
                c["off"]=c["readout"]+c["controller"]
            diff["interaction"]=estimate("diagonal","off")
        return dict(n=total["n"],correct={a:total[a] for a in names},diff=diff,
                    discordant=dict(self.tallies[key]),clusters=len(clusters))


def verify_run(rule,t,block,report,feedback,previous,native):
    arm=rule.arm
    k=len(feedback["table"])
    batch=len(block)
    taken=[j for j,r in enumerate(block) if r[1] is not None]
    assert report["retained"]==previous+len(taken)
    assert report["params"]>0 and report["archive"]>0
    if not t:
        assert not report["control"] and not report["checkpoints"]
        assert all(len(r)==6 and r[2:]==[None,None,1,r[1]] for r in block)
        for s,l,*_ in block:
            check_id(s,k)
            check_id(l,k)
        assert len(taken)==batch
        return
    pick,groups=rule.choose(t,[r[2] for r in block])
    assert pick==taken
    offset=8 if native else 6
    pending=(4+int(arm=="both")) if t>=2 and arm in DELAYED else 0
    ordinary=[r[:6] for r in block]
    assert ordinary==deliver([r[:4] for r in block],rule.gate)
    for row in block:
        assert len(row)==offset+pending
        check_id(row[0],k)
        if row[1] is not None:
            check_id(row[1],k)
            assert row[3]>=0 and math.isfinite(row[3])
        else:
            assert row[3] is None
        if native:
            check_id(row[6],k)
            if row[1] is not None:
                check_id(row[7],k)
            else:
                assert row[7] is None
        for z in row[offset:]:
            check_id(z,k)
    short=[r[6] if native else r[0] for r in block]
    temp=[[r[offset+g] for r in block] for g in range(min(4,pending))]
    control=rule.close(t,ordinary,groups,short,temp,feedback)
    assert report["control"]==control
    expected=[]
    if t<=5 and arm in DELAYED:
        expected=[len(taken)-q[0] for q in control["now"]]
        if arm=="both":
            expected.append(sum(control["kept"]))
    for n,clone in zip(expected,report["checkpoints"],strict=True):
        assert clone["kept"]==n and clone["retained"]==previous+n
        assert clone["fallback"]==(t==1 and n<8)


def cross_replay(seed,t,block,aux,controller,k):
    g0=[r[1] for r in aux]
    p0=schedule(seed,t,g0,[0.]*4,"low")[0]
    p1=controller.choose(t,g0)[0]
    p2=schedule(seed,t,[r[2] for r in block],[0.]*4,"low")[0]
    pred={}
    for j,(a,selection) in enumerate(zip(GRID,(p0,p1,p2))):
        trace=[]
        assert [i for i,v in enumerate(aux) if v[2+j] is not None]==selection
        for row,r in zip(aux,block,strict=True):
            s,g=row[:2] if j!=2 else (r[0],r[2])
            check_id(s,k)
            l,b=row[2+j] or (None,None)
            if l is not None:
                check_id(l,k)
            trace.append([s,l,g,b])
        gate=controller.gate if j==1 else Thresholds()
        pred[a]=[r[5] for r in deliver(trace,gate)]
    pred["both"]=[r[5] for r in block]
    return pred


def charge(parts,seen,usage,seed,t,arm,block,event,native):
    n=len(block)
    q=sum(r[1] is not None for r in block)
    accepted=sum(r[4] for r in block)
    usage.update(dict(n=n,query=q,accepted=accepted,fit=event["learn"],controller=event["overhead"]))
    usage["archive"]=max(usage["archive"],event["archive"])
    usage["params"]=max(usage["params"],event["params"])
    for idx,item in enumerate(event["checkpoints"]):
        role="diagnostic" if idx==4 else "auxiliary"
        usage[role]+=item["seconds"]
        usage[role+"_fits"]+=1
        usage["fallback"]+=int(item["fallback"])
    if t:
        usage.update(dict(warm_n=n,warm_q=q,warm_kept=accepted,
                          replaced=sum(r[0]!=r[5] for r in block),available=n//5))
    if native:
        tag=f"{seed}_{t}"+("_"+arm if t else "")
        for label,c in (("short",n),("long",q)):
            name=tag+"_"+label
            part=parts[name]
            assert part["n"]==c
            seen.add(name)
            usage["forward"]+=part["seconds"]
            usage["tokens"]+=part["tokens"]
            usage[label+"_tokens"]+=part["tokens"]


def same(counter,block,reference):
    assert len(block)==len(reference)
    for r,p in zip(block,reference,strict=True):
        query=r[1] is not None
        hit=query and p[1] is not None
        counter["n"]+=1
        counter["agreement"]+=int(r[5]==p[5])
        counter["short"]+=int(r[0]==p[0])
        counter["short_same_state"]+=int(r[0]==r[6])
        counter["long_same_state"]+=int(query and r[1]==r[7])
        counter["queries"]+=int(query)
        counter["intersection"]+=int(hit)
        counter["union"]+=int(query or p[1] is not None)
        counter["long"]+=int(hit and r[1]==p[1])


def reference(seeds):
    allowed=set(seeds)
    with (stage(94)/"recorded"/"decisions.jsonl").open() as f:
        for line in f:
            r=json.loads(line)
            if r[0] in allowed:
                yield r


def group_effects(selected,target,old,new,offset,output):
    def joint(u):
        return int(old[u]==old[target] and new[u]==new[target])
    for g in GROUPS:
        full=selected[6] if offset==8 else selected[0]
        alt=selected[offset+g]
        d=output[g]
        d["visible"]+=int(old[full]==old[target])-int(old[alt]==old[target])
        d["joint"]+=joint(full)-joint(alt)
        d["fine"]+=int(full==target)-int(alt==target)
        d["different"]+=int(full!=alt)
        d["n"]+=1


def evaluate(w,it,seeds,steps,parts,seen,native,ref,gold):
    ledger=Ledger(w)
    arms=ACTIVE if native else ARMS
    offset=8 if native else 6
    pairs=tuple(("both",a) for a in arms if a!="both")
    if not native:
        pairs+=(("trim","both"),("trim","low"),("current","low"))
    teaching=(("complete","adopted"),("native","adopted"))
    bills={a:Counter() for a in arms}
    fidelity={a:Counter() for a in arms}
    orders=[]
    for j,seed in enumerate(seeds):
        if world(seed)!=w:
            continue
        routes=tables(seed)
        feedback=generate(seed,gold)
        rules={a:Planner(a,seed) for a in arms}
        course=[]
        prior=Counter()
        rejected=0
        for t,ids in enumerate(stream(seed)):
            old,new=routes[t:t+2]
            n=len(ids)
            raw=[next(it) for i in ids]
            assert all(r[:3]==[seed,t,i] and len(r)==4+len(arms) for r,i in zip(raw,ids,strict=True))
            blocks={a:[r[3+h] for r in raw] for h,a in enumerate(arms)}
            if not t:
                assert all(b==blocks["both"] for b in blocks.values())
            if t in (1,2) and not native:
                assert all(r[3][:6]==r[4][:6]==r[5][:6] for r in raw)
            step=steps[j][t]
            grid=None
            if not native and t>=3:
                assert step["extra_views"]==3*(n//5)
                grid=cross_replay(seed,t,blocks["both"],[r[-1] for r in raw],rules["both"],len(old))
            else:
                assert step["extra_views"]==0 and all(r[-1] is None for r in raw)
            if native:
                cached=[next(ref) for _ in ids]
                assert all(c[:3]==r[:3] for c,r in zip(cached,raw,strict=True))
                if t:
                    for h,a in enumerate(arms):
                        same(fidelity[a],blocks[a],[r[3+h] for r in cached])
            events=step["methods"]
            for a,b in blocks.items():
                verify_run(rules[a],t,b,events[a],feedback[t],prior[a],native)
                prior[a]=events[a]["retained"]
                charge(parts,seen,bills[a],seed,t,a,b,events[a],native)
            info=dict(t=t,n=n,correct=Counter(),short=Counter(),query={},adopt={})
            for a,b in blocks.items():
                info["query"][a]=sum(r[1] is not None for r in b)
                info["adopt"][a]=sum(r[4] for r in b)
            if t>=2:
                info.update(teach=Counter(),withheld=rejected,effects=[Counter() for _ in GROUPS])
            for h,i in enumerate(ids):
                y=gold[i]
                def joint(z):
                    return int((old[z],new[z])==(old[y],new[y]))
                delivered={a:joint(b[h][5]) for a,b in blocks.items()}
                short={a:joint(b[h][0]) for a,b in blocks.items()}
                info["correct"].update(delivered)
                info["short"].update(short)
                if t==0:
                    continue
                ledger.add("served",y,delivered,pairs)
                ledger.add("fine",y,{a:int(b[h][5]==y) for a,b in blocks.items()})
                ledger.add("changed" if old[y]!=new[y] else "stable",y,delivered)
                if t>=3:
                    ledger.add("late",y,delivered,pairs)
                    ledger.add("solo",y,short,pairs)
                    ledger.add("solo_fine",y,{a:int(b[h][0]==y) for a,b in blocks.items()})
                r=blocks["both"][h]
                if t>=2:
                    preds=dict(complete=r[6] if native else r[0],adopted=r[offset+4],native=r[0])
                    teach={a:joint(z) for a,z in preds.items()}
                    info["teach"].update(teach)
                    ledger.add("teach",y,teach,teaching)
                    ledger.add("teach_fine",y,{a:int(z==y) for a,z in preds.items()})
                    if rejected:
                        ledger.add("exposed",y,teach,teaching)
                    if not rejected:
                        assert preds["complete"]==preds["adopted"]
                    group_effects(r,y,old,new,offset,info["effects"])
                if grid is not None:
                    ledger.add("grid",y,{a:joint(pred[h]) for a,pred in grid.items()},PAIRS_GRID)
            if t>=2:
                for d,signal in zip(info["effects"],events["both"]["control"]["later"],strict=True):
                    assert d["visible"]==signal[1]-signal[2]
                    d["source"]=signal[0]
            course.append(info)
            rejected=info["query"]["both"]-info["adopt"]["both"]
        orders.append(dict(seed=seed,steps=course))
    for bill in bills.values():
        assert bill["warm_q"]<=bill["available"]
        bill["seconds"]=sum(bill[k] for k in ("fit","controller","forward","auxiliary"))
    main=("served","fine","late","solo","solo_fine","changed","stable")
    extra=("teach","teach_fine","exposed")
    result={key:ledger.metrics(key,arms,pairs) for key in main}
    result.update({key:ledger.metrics(key,TEACH,teaching) for key in extra})
    if not native:
        result["grid"]=ledger.metrics("grid",GRID,PAIRS_GRID)
    if w!="bank":
        for key in ("served","solo","teach"):
            result[key+"_intents"]=ledger.metrics(key,TEACH if key=="teach" else arms,
                                                  teaching if key=="teach" else pairs,True)
    s=result["served"]["diff"]
    late=result["solo"]["diff"]
    test=dict(protect=all(s["both-"+a][1]>=-.01 for a in ("low","current")),
              transfer=all(late["both-"+a][1]>0 for a in ("current","shift")),
              teaching=result["teach"]["diff"]["complete-adopted"][1]>0)
    test["main"]=test["protect"] and test["transfer"]
    if not native:
        test["save"]=s["trim-both"][1]>=-.01 and bills["trim"]["warm_q"]<bills["both"]["warm_q"]
    else:
        test["fidelity"]=all(d["agreement"]>=.99*d["n"] for d in fidelity.values())
    return dict(summary=result,orders=orders,usage=bills,agreement=fidelity,passed=test)


def analyze(rows,cost,native,reference_rows=None,simulated=None):
    seeds=tuple(cost["seeds"])
    assert cost["native"]==native
    assert seeds in (FEW,PAIRS) if native else seeds==SEEDS
    assert len(cost["steps"])==len(seeds) and all(len(s)==7 for s in cost["steps"])
    parts={s["name"]:s for s in cost["parts"]}
    assert len(parts)==len(cost["parts"])
    it=iter(rows)
    ref=reference(seeds) if native and reference_rows is None else iter(reference_rows or [])
    seen=set()
    worlds={w:evaluate(w,it,seeds,cost["steps"],parts,seen,native,ref,
                       labels(w) if simulated is None else simulated[w]) for w in WORLDS}
    assert seen==set(parts)
    assert next(it,None) is None and next(ref,None) is None
    return dict(worlds=worlds,passed={a:all(r["passed"][a] for r in worlds.values())
                                      for a in worlds["bank"]["passed"]})
