"""Acquire a persistent action using independent, label-free direction predictions."""
import importlib.util
import json
import random
import time
import urllib.request
from collections import Counter
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
prior = HERE.parent / ("phase7" if (HERE.parent/"phase7").is_dir() else "trial07")
spec = importlib.util.spec_from_file_location("acquire7",prior/"experiment.py")
phase7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase7)
base = phase7.base
chooser = phase7.chooser


def choose(prompt, labels, cache):
    if prompt in cache:
        return cache[prompt]
    payload=dict(model="worker",messages=[dict(role="user",content=prompt)],temperature=0,
                 seed=821,max_tokens=2,guided_choice=labels)
    req=urllib.request.Request("http://127.0.0.1:18741/v1/chat/completions",data=json.dumps(payload).encode(),
                               headers={"Content-Type":"application/json"})
    for attempt in range(3):
        try:
            with base.OPENER.open(req,timeout=120) as res:
                reply=json.load(res)
            break
        except OSError:
            if attempt==2: raise
            time.sleep(2)
    value=reply["choices"][0]["message"]["content"].strip()
    if value not in labels:
        raise RuntimeError("Constrained reply outside advertised choices")
    with (base.ROOT/"calls.jsonl").open("a") as f:
        print(json.dumps(dict(prompt=prompt,value=value,usage=reply["usage"])),file=f)
    cache[prompt]=value
    return value


def direction(before,after):
    x,y=Decimal(before),Decimal(after)
    return "U" if y>x else "D" if y<x else "S"


def pool_for(events,domain,opts,rng):
    col, statuses, _=base.DOMAINS[domain]
    pool=[]
    for k in range(32):
        rows=rng.sample(events[k%4]["rows"],3)
        other=[r.copy() for r in rows]
        if k%4==0:
            other.pop()
        elif k%4==1:
            other[0][col]*=3
        elif k%4==2:
            other[0]["status"]=rng.choice([s for s in statuses if s!=other[0]["status"]])
        else:
            other.append(other[0].copy())
        before=phase7.outputs(base.empty(domain),opts,rows)
        after=phase7.outputs(base.empty(domain),opts,other)
        pool.append(dict(before=rows,after=other,outputs=list(zip(before,after)),
                         directions=[direction(x,y) for x,y in zip(before,after)]))
    return pool


def revise(reqs, pool, prior_index, order, adaptive, cache):
    possible=list(range(len(pool[0]["directions"])))
    signatures=[tuple(p["outputs"][i] for p in pool) for i in possible]
    todo=order.copy()
    evidence=[]
    for _ in range(4):
        if len({signatures[i] for i in possible})<=1:
            break
        def concentration(j):
            parts=Counter(pool[j]["directions"][i] for i in possible)
            return sum(n*n for n in parts.values())
        j=min(todo,key=concentration) if adaptive else todo[0]
        todo.remove(j)
        p=pool[j]
        prompt=("For the calculation requested, predict how the resulting number changes from the before table to "
                "the after table. U means larger, S means unchanged, D means smaller. Return one symbol.\n"+
                json.dumps(dict(requests=reqs,before=p["before"],after=p["after"]),separators=(",",":")))
        observed=choose(prompt,["U","S","D"],cache)
        possible=[i for i in possible if p["directions"][i]==observed]
        evidence.append(dict(probe=j,prediction=observed,remaining=len(possible)))
    if prior_index in possible:
        index,reason=prior_index,"prior_survives"
    elif not possible:
        index,reason=prior_index,"inconsistent"
    elif len({signatures[i] for i in possible})==1:
        index,reason=possible[0],"one_behavior"
    else:
        index,reason=prior_index,"ambiguous"
    return dict(index=index,reason=reason,probes=evidence)


def stream(domain,seq,cache):
    folder=base.ROOT/domain/str(seq)
    for stage in range(1,5):
        path=folder/f"s{stage}.json"
        if path.exists():
            continue
        update=chooser.updates[domain,seq,stage]
        task=update["task"]
        if not update["diag"]["valid"]:
            base.save(path,dict(task=task,skipped=True))
            continue
        original=update["proposal"]["parsed"]["action"]
        opts=phase7.nearby(original,domain,random.Random(f"probe-v1/{domain}/{seq}/{stage}"))
        reqs=chooser.examples[domain][task][:4]
        labels=[chr(65+i) for i in range(len(opts))]
        prompt=("Select the action that implements the requests. Each action specifies the reduction, status filter "
                "and sign filter. * means all statuses. abs_sum adds magnitudes. Return the option letter.\n"+
                json.dumps(dict(requests=reqs,options=dict(zip(labels,opts))),separators=(",",":")))
        prior_index=labels.index(choose(prompt,labels,cache))
        rng=random.Random(f"witness-v1/{domain}/{seq}/{stage}")
        pool=pool_for(base.cases(domain,seq,task,"adapt",4),domain,opts,rng)
        order=rng.sample(range(len(pool)),len(pool))
        arms=dict(original=dict(index=opts.index(original)),description=dict(index=prior_index))
        for a in ("random","adaptive"):
            arms[a]=revise(reqs,pool,prior_index,order,a=="adaptive",cache)
        base.save(path,dict(task=task,options=opts,arms=arms))
    print(domain,seq,flush=True)


if __name__=="__main__":
    p=base.ROOT/"calls.jsonl"
    cache={v["prompt"]:v["value"] for v in map(json.loads,p.read_text().splitlines())} if p.exists() else {}
    for seq in range(80,88):
        for domain in chooser.examples:
            stream(domain,seq,cache)
    base.save(base.ROOT/"complete.json",dict(streams=24,updates=96))
