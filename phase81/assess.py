"""Accounted suffixes, timing evidence, accuracy and differences between KV cache policies."""
from schedule81 import HERE,stage,corpus,stream,FLOWS,WORLDS,ARMS,order
from create80 import labels,tables,DOMAIN
from collections import Counter
import sys
import math
sys.path.insert(0,str(stage(53)))
from analysislib import stats,save_or_check

PAIRS=(("reuse_single","reuse_all"),("isolate_single","isolate_all"),
       ("reuse_single","isolate_single"),("reuse_all","isolate_all"))


def check(trace,parts,name,r,k,t):
    full=name.endswith("_all")
    n=len(r)
    selected=[i for i,row in enumerate(r) if row[3]>0]
    assert len(selected)==(n if full or not t else n//5)
    for word,short,gap,l,lc,s,sc in r:
        assert 0<=word<k and (0<=lc<l or (lc==l==0 and word==short))
        assert (s==sc==0 and short is None) if full else (0<=sc<s and 0<=short<k)
        assert (gap is None) if (full or not t) else (math.isfinite(gap) and gap>=0)
        assert "_isolate_" not in name or lc==sc==0
    if not full and t:
        assert selected==sorted(sorted(range(n),key=lambda i:r[i][2])[:n//5])
    v=trace[t]
    assert v["t"]==t and v["total"]>=v["serve"]>0
    add=Counter(total=v["total"],serve=v["serve"],train=v["learn"],selected=len(selected))
    for read,i in (("long",3),("short",5)):
        if full and i==5:
            continue
        x=parts.pop(name+f"_{t}_{read}")
        assert x["n"]==sum(bool(r0[i]) for r0 in r)
        assert x["tokens"]==sum(r0[i] for r0 in r) and x["cached"]==sum(r0[i+1] for r0 in r)
        assert x["computed"]==x["tokens"]-x["cached"]>=x["n"]
        assert 0<x["generate"]<=x["seconds"]
        for field in ("n","tokens","cached","computed","generate","seconds"):
            add[field]+=x[field]
            add[read+"_"+field]+=x[field]
    assert v["serve"]>=add["seconds"]
    return add


def evaluate(world,it,runs,parts):
    truth=labels(world)
    k=77 if world=="bank" else 150
    usage={a:Counter() for a in ARMS}
    differences=Counter()
    observations=[]
    orders=[]
    for seed in FLOWS:
        if corpus(seed)!=world:
            continue
        trace={}
        for a in order(seed):
            trial=next(runs)
            assert (seed,a)==(trial["seed"],trial["mode"]) and len(trial["updates"])==7
            trace[a]=trial["updates"]
        details={a:Counter() for a in ARMS}
        later={a:Counter() for a in ARMS}
        route=tables(seed)
        hit=Counter()
        for t,b in enumerate(stream(seed)):
            batch={a:[] for a in ARMS}
            old,new=route[t:t+2]
            for i in b:
                s,u,j,*q=next(it)
                assert (s,u,j)==(seed,t,i)
                gold=truth[i]
                row=dict(stratum=0,site=gold if k==77 else DOMAIN[gold])
                exact=row.copy()
                for a,packet in zip(ARMS,q,strict=True):
                    batch[a].append(packet)
                    y=packet[0]
                    row[a]=int((old[y],new[y])==(old[gold],new[gold]))
                    exact[a]=int(y==gold)
                    hit[a]+=row[a]
                observations.append((t,row,exact))
                assert q[0][3]==q[3][3] and q[1][5]==q[2][5]
                for j,m in ((0,"all"),(1,"single")):
                    differences[m]+=int(q[j][0]!=q[-1-j][0])
                differences["selected"]+=int(bool(q[1][3])!=bool(q[2][3]))
            for a in ARMS:
                summary=check(trace[a],parts,f"{seed}_{a}",batch[a],k,t)
                usage[a].update(summary)
                details[a].update(summary)
                assert trace[a][t]["retained"]==details[a]["selected"]
                if t:
                    later[a].update(summary)
        assert all((d["long_cached"]>0)==a.startswith("reuse_") for a,d in details.items())
        assert details["reuse_all"]["tokens"]==details["isolate_all"]["tokens"]
        orders.append(dict(seed=seed,usage=details,later=later,correct=hit))
    summary={q:stats([r[idx] for r in observations if r[0]>=start],ARMS,PAIRS,810)
             for q,idx,start in (("joint",1,0),("fine",2,0),("later",1,1))}
    passed={}
    for a,b in PAIRS[:2]:
        valid=summary["joint"]["diff"][a+"-"+b][1]>=-.01
        test={key:all(u["usage"][a][key]<u["usage"][b][key] for u in orders)
              for key in ("computed","generate","total")}
        passed[a.split("_")[0]]=dict(quality=valid,**test,combined=valid and all(test.values()))
    return dict(orders=orders,usage=usage,summary=summary,different=differences,passed=passed)


def score(rows,cost):
    runs=iter(cost["trials"])
    parts={p["name"]:p for p in cost["parts"]}
    assert len(parts)==len(cost["parts"])
    it=iter(rows)
    worlds={w:evaluate(w,it,runs,parts) for w in WORLDS}
    assert next(it,None) is None and next(runs,None) is None and not parts
    return dict(worlds=worlds,passed={k:all(w["passed"][k]["combined"] for w in worlds.values())
                                   for k in ("reuse","isolate")})


if __name__=="__main__":
    save_or_check(HERE,score)
