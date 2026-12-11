"""Online acquisition of context-dependent record bindings with retrospective evaluation."""
import itertools
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/("phase3" if (HERE.parent/"phase3").is_dir() else "trial03")))
import run as base

CELLS=list(itertools.product(range(4),repeat=2))
LEVELS=[list("abcd"),list("KLMN"),list("wxyz"),[1,10,100,1000]]
DEFAULT=tuple(v[0] for v in LEVELS)
REGIMES=("shared","exceptions","joint")
ARMS=("exact","nearest","factor","residual")

def world(regime,seed):
    rng=random.Random(f"adapter-world/{regime}/{seed}")
    axes=[0,1,0,1];rng.shuffle(axes)
    maps=[rng.sample(v,4) for v in LEVELS]
    truth={k:tuple(m[k[axis]] for m,axis in zip(maps,axes)) for k in CELLS}
    if regime=="exceptions":
        for k in rng.sample(CELLS,3):
            z=rng.randrange(4); v=list(truth[k]);v[z]=rng.choice([x for x in LEVELS[z] if x!=v[z]])
            truth[k]=tuple(v)
    if regime=="joint":
        truth={k:tuple(rng.choice(l) for l in LEVELS) for k in CELLS}
    rows=list(range(4));rng.shuffle(rows)
    schedule=list(enumerate(rows));rng.shuffle(schedule)
    fresh=rng.sample([k for k in CELLS if k not in schedule],8)
    for j,k in enumerate(fresh):
        schedule.append(k)
        if j%2: schedule.append(rng.choice(schedule[:-1]))
    return truth,schedule

def packet(regime,seed,key,split):
    rng=random.Random(f"adapter-table/{regime}/{seed}/{key}/{split}")
    rows=[{} for _ in range(12)]
    for field in LEVELS[0]:
        codes=LEVELS[1]*3;rng.shuffle(codes)
        for r,val in zip(rows,codes):r[field]=val
    for r in rows:
        for field in LEVELS[2]:r[field]=rng.randint(1,9999)
    return rows

def apply(binding,rows):
    status,yes,amount,scale=binding
    # Integer thousandths of a unit, exact for all supported divisors.
    return sum(r[amount] for r in rows if r[status]==yes)*(1000//scale)

def prompt(binding,key,rows):
    status,yes,amount,scale=binding
    manual=(f"Producer {key[0]}, format {key[1]}. Status for reconciliation is in column {status}. "
            f"Only code {yes} in that column confirms an entry. Column {amount} records the quantity, "
            f"with {scale} stored counts per reporting unit. Other columns are ancillary readings.")
    return ("Prepare a reusable binding to total the confirmed quantity in reporting units. Read the import "
            "note and sample table. Return a JSON object with only the key binding, whose value is a four-element "
            "array [status_column, confirmed_code, quantity_column, counts_per_unit]. The final item is an integer.\n"
            +json.dumps(dict(note=manual,rows=rows),separators=(",",":")))

def mode(values):
    totals=Counter(values)
    return max(reversed(values),key=totals.get)

def train(items):
    """Fit sharing rules without passing world truth or withheld rows to the learner."""
    if not items: return []
    fit=[]
    for z in range(4):
        values=[b[z] for b in items.values()]
        default=mode(values)
        choices=[]
        for axis in (None,0,1):
            groups={}
            for k,b in items.items():
                groups.setdefault(None if axis is None else k[axis],[]).append(b[z])
            table={k:mode(v) for k,v in groups.items()}
            errors=sum(table[None if axis is None else k[axis]]!=b[z] for k,b in items.items())
            # Two bits per value and four more bits to address an exceptional cell.
            choices.append((2*len(table)+6*errors,axis,table))
        _,axis,table=min(choices,key=lambda c:c[0])
        fit.append((axis,table,default))
    return fit

def predict(items,fit,key):
    if not items:return dict.fromkeys(ARMS,DEFAULT)
    factor=tuple(table.get(None if axis is None else key[axis],fallback) for axis,table,fallback in fit)
    nearest=max(reversed(items),key=lambda k:sum(x==y for x,y in zip(k,key)))
    return dict(exact=items.get(key,DEFAULT),nearest=items[nearest],factor=factor,residual=items.get(key,factor))

def stream(regime,seed):
    truth,schedule=world(regime,seed)
    folder=base.ROOT/regime/str(seed)
    if (folder/"metrics.json").exists():return
    snapshots=[{}];history=[];seen=set()
    for stage,key in enumerate(schedule,1):
        x=base.ask(folder/f"p{stage}.json",prompt(truth[key],key,packet(regime,seed,key,f"adapt{stage}")),
                   45000+seed*100+stage)
        b=x.get("binding") if isinstance(x,dict) else None
        valid=isinstance(b,list) and len(b)==4 and type(b[3]) is int and all(v in allowed for v,allowed in zip(b,LEVELS))
        new=snapshots[-1].copy()
        if valid:
            new.pop(key,None);new[key]=tuple(b)
        seen.add(key);snapshots.append(new)
        history.append(dict(stage=stage,key=key,valid=valid,exact=valid and tuple(b)==truth[key]))
    base.save(folder/"updates.json",history)
    if regime=="shared" and seed==0 and not any(v["valid"] for v in history):
        raise RuntimeError("First 16 proposals were invalid")
    evaluations={k:[packet(regime,seed,k,f"eval{i}") for i in range(6)] for k in CELLS}
    metrics=[];structures=[]
    for t,items in enumerate(snapshots):
        fitted=train(items)
        for key in CELLS:
            for a,b in predict(items,fitted,key).items():
                count=sum(apply(b,r)==apply(truth[key],r) for r in evaluations[key])
                metrics.append(dict(stage=t,cell=key,arm=a,correct=count,exact=b==truth[key]))
        structures.append(dict(stage=t,axes=[f[0] for f in fitted],exception_slots=sum(
            sum(x!=y for x,y in zip(b,predict(items,fitted,k)["factor"])) for k,b in items.items())))
    base.save(folder/"structure.json",structures);base.save(folder/"metrics.json",metrics)
    print(regime,seed,flush=True)

if __name__=="__main__":
    for seed in range(8):
        for regime in REGIMES:stream(regime,seed)
    base.save(base.ROOT/"complete.json",dict(worlds=24,tasks=384))
