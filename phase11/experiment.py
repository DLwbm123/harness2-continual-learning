"""Evidence-gated propagation under unannounced local and shared contract changes."""
import importlib.util
import random
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
prev=HERE.parent/("phase10" if (HERE.parent/"phase10").is_dir() else "trial10")
spec=importlib.util.spec_from_file_location("adapters",prev/"experiment.py")
ad=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)
base=ad.base
ARMS=("point","immediate","confirmed")

def scenario(seed):
    rng=random.Random(f"drift11/{seed}")
    axes=[0,0,1,1];rng.shuffle(axes)
    maps=[rng.sample(v,4) for v in ad.LEVELS]
    truth={k:tuple(m[k[a]] for m,a in zip(maps,axes)) for k in ad.CELLS}
    phases=[(truth,rng.sample(ad.CELLS,16),set(),"initial")]
    fields=rng.sample(range(4),2)
    kinds=("local","shared") if seed%2==0 else ("shared","local")
    for z,kind in zip(fields,kinds):
        key=rng.choice(ad.CELLS);axis=axes[z]
        affected={key} if kind=="local" else {k for k in ad.CELLS if k[axis]==key[axis]}
        val=rng.choice([v for v in ad.LEVELS[z] if v!=truth[key][z]])
        truth=truth.copy()
        for k in affected:
            revised=list(truth[k]);revised[z]=val;truth[k]=tuple(revised)
        order=[key,*rng.sample([k for k in ad.CELLS if k!=key],7)]
        phases.append((truth,order,affected,kind))
    return phases

def acquire(folder,seed,t,key,truth):
    p=folder/f"p{t}.json"
    doc=ad.prompt(truth[key],key,ad.packet("drift",seed,key,f"a{t}"))
    reply=base.ask(p,doc,51000+seed*40+t)
    b=reply.get("binding") if isinstance(reply,dict) else None
    valid=isinstance(b,list) and len(b)==4 and type(b[3]) is int and all(v in allowed for v,allowed in zip(b,ad.LEVELS))
    return tuple(b) if valid else None

def update(arm,state,history,axes,t,key,new):
    old=state[key]
    count=0
    for z,axis in enumerate(axes):
        if axis is None or old[z]==new[z] or arm=="point":continue
        expand=arm=="immediate"
        if arm=="confirmed":
            recent=[(k,x,y) for s,k,x,y in history if t-s<=6 and k[axis]==key[axis]]
            # Seek a compatible witness followed only by observations supporting the revision.
            expand=any(k!=key and x[z]==old[z] and y[z]==new[z] and all(v[z]==new[z] for _,_,v in recent[i+1:])
                       for i,(k,x,y) in enumerate(recent))
        if expand:
            for k,b in list(state.items()):
                if k!=key and k[axis]==key[axis] and b[z]==old[z]:
                    l=list(b);l[z]=new[z];state[k]=tuple(l);count+=1
    state[key]=new
    history.append((t,key,old,new))
    return count

def stream(seed):
    folder=base.ROOT/str(seed)
    if (folder/"metrics.json").exists():return
    initial,*later=scenario(seed)
    truth,order,_,_=initial
    items={};records=[]; metrics=[]
    for t,k in enumerate(order,1):
        b=acquire(folder,seed,t,k,truth)
        if b is not None:items[k]=b
        records.append(dict(stage=t,key=k,binding=b,exact=b==truth[k]))
    if seed==0 and not items:raise RuntimeError("No valid initial proposals")
    fit=ad.train(items)
    axes=[f[0] for f in fit] if fit else [None]*4
    start={k:ad.predict(items,fit,k)["residual"] for k in ad.CELLS}
    states={a:start.copy() for a in ARMS}
    histories={a:[] for a in ARMS}
    tests={k:[ad.packet("drift",seed,k,f"eval{i}") for i in range(6)] for k in ad.CELLS}
    for truth,order,affected,kind in later:
        visited=set()
        expected={k:[ad.apply(truth[k],r) for r in tests[k]] for k in ad.CELLS}
        for k in order:
            t+=1
            b=acquire(folder,seed,t,k,truth);visited.add(k)
            records.append(dict(stage=t,key=k,binding=b,exact=b==truth[k]))
            for a in ARMS:
                state=states[a];before=state.copy()
                writes=update(a,state,histories[a],axes,t,k,b) if b is not None else 0
                cells=[]
                for key in ad.CELLS:
                    hits=[ad.apply(state[key],r)==v for r,v in zip(tests[key],expected[key])]
                    old=[ad.apply(before[key],r)==v for r,v in zip(tests[key],expected[key])]
                    cells.append(dict(key=key,affected=key in affected,revisited=key in visited,current=key==k,
                                      correct=sum(hits),exact=truth[key]==state[key],
                                      fixed=sum(y and not x for x,y in zip(old,hits)),
                                      damaged=sum(x and not y for x,y in zip(old,hits))))
                metrics.append(dict(stage=t,kind=kind,arm=a,writes=writes,cells=cells))
    base.save(folder/"updates.json",records);base.save(folder/"metrics.json",metrics)
    print("world",seed,flush=True)

if __name__=="__main__":
    for seed in range(24):stream(seed)
    base.save(base.ROOT/"complete.json",dict(worlds=24,tasks=768))
