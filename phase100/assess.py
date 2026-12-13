"""Paired evaluation, with the original start state fixed at every intervention."""
from plan100 import HERE,ARMS,SEEDS,WORLDS,world,stream,stage,split,recorded
from material94 import tables,labels,DOMAIN
from measure94 import Ledger,save_or_check
from collections import Counter
PAIRS=(("all","base"),("all","agree"),("all","differ"),("agree","base"),
       ("differ","base"),("equal_differ","equal_agree"))
INTERACTION=("diagonal","off")


def add(ledger,kind,y,z):
    ledger.add(kind,y,dict(z,diagonal=z["all"]+z["base"],off=z["agree"]+z["differ"]),PAIRS)


def evaluate(w,y,events,it,original):
    ledger=Ledger(w)
    orders=[]
    total=Counter()
    for j,seed in enumerate(SEEDS):
        if world(seed)!=w:
            continue
        past=0
        route=tables(seed)
        steps=[]
        assert len(events[j])==6
        for t,ids in enumerate(stream(seed)):
            before=[next(original) for i in ids]
            assert all(v[:3]==[seed,t,i] for v,i in zip(before,ids,strict=True))
            rows=[r[3] for r in before]
            info=dict(t=t)
            if t<6:
                data=events[j][t]
                if t:
                    choices,meta=split(seed,t,rows)
                    assert data["source"]==meta
                    total.update(meta)
                    info["source"]=meta
                else:
                    choices={"all":list(range(len(ids)))}
                for a,selection in choices.items():
                    entry=data["cost"][a]
                    assert entry["retained"]==past+len(selection)
                    if entry["shared"] is not None:
                        assert selection==choices[entry["shared"]]
                past+=len(choices["all"])
            if t>=2:
                a,b=route[t:t+2]
                good=Counter()
                for i,old in zip(ids,rows,strict=True):
                    r=next(it)
                    assert r[:3]==[seed,t,i] and all(type(z)==int and 0<=z<len(a) for z in r[3:])
                    answers=dict(zip(ARMS,r[3:],strict=True))
                    assert answers["all"]==old[0] and answers["base"]==old[-1]
                    ref=y[i]
                    outcome={k:int((a[u],b[u])==(a[ref],b[ref])) for k,u in answers.items()}
                    good.update(outcome)
                    add(ledger,"joint",ref,outcome)
                    add(ledger,"fine",ref,{k:int(u==ref) for k,u in answers.items()})
                    add(ledger,"weak",ref,{k:int(a[u]==a[ref]) for k,u in answers.items()})
                info.update(n=len(ids),correct=good)
            steps.append(info)
        orders.append(dict(seed=seed,steps=steps))
    results={k:ledger.metrics(k,ARMS,(*PAIRS,INTERACTION)) for k in ("joint","fine","weak")}
    if w=="moving":
        results["intents"]=ledger.metrics("joint",ARMS,(*PAIRS,INTERACTION),True)
    tests=results["joint"]["diff"]
    passed=dict(differ=tests["all-agree"][1]>0,agree=tests["all-differ"][1]>0)
    return dict(orders=orders,source=total,summary=results,passed=passed)


def score(rows,cost,reference=None,gold=None):
    assert tuple(cost["seeds"])==SEEDS and len(cost["steps"])==len(SEEDS)
    original=recorded(stage(94)/"recorded"/"decisions.jsonl") if reference is None else iter(reference)
    it=iter(rows)
    worlds={w:evaluate(w,labels(w) if gold is None else gold[w],cost["steps"],it,original) for w in WORLDS}
    assert next(it,None) is None and next(original,None) is None
    return dict(worlds=worlds,passed={k:all(r["passed"][k] for r in worlds.values()) for k in ("agree","differ")})


if __name__=="__main__":
    save_or_check(HERE,score)
