"""After-exit validation of chronological actions, quota compliance and measured forward cost."""
from setup80 import HERE,SEEDS,ARMS,LIMITED,SIZE,WORLDS,stage,corpus,stream
from create80 import labels,tables,DOMAIN
from collections import Counter
import math
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import stats,save_or_check

PAIRS=tuple(("single",a) for a in ARMS[:-1])+(("joint","all"),("joint","scalar"),
        ("joint","keep"),("joint","rewrite"),("rewrite","keep"))


def budget(parts,billed,used,a,name,n):
    p=parts[name]
    assert p["n"]==n
    billed.add(name)
    b=used[a]
    b["calls"]+=n
    b["short" if name.endswith("_short") else "long"]+=n
    b["tokens"]+=p["tokens"]
    b["forward"]+=p["seconds"]


def validate(arm,n,step,x):
    limit=n if step==0 or arm=="all" else n//5
    bigger=(1<<len(LIMITED))-1
    assert all(0<=b<=bigger for b,*_ in x)
    if arm=="all":
        return
    j=LIMITED.index(arm)
    flagged=[i for i,r in enumerate(x) if r[0]&(1<<j)]
    assert len(flagged)==limit
    gap=[r[2][j] for r in x]
    if not step:
        assert all(q is None for q in gap) and all(len(set(p))==1 for b,p,g,v in x)
        return
    assert all(math.isfinite(v) and v>=0 for v in gap)
    ids=sorted(range(n),key=lambda i:gap[i])[:limit]
    assert flagged==sorted(ids)
    assert all(b&(1<<j) or p[1+j]==v[j] for b,p,g,v in x)


def path(seed,it,events,truth):
    schedule=tables(seed)
    outcome=[]
    history=[]
    k=77 if corpus(seed)=="bank" else 150
    for t,batch in enumerate(stream(seed)):
        old,new=schedule[t:t+2]
        block=[]
        rows=[]
        for i in batch:
            which,step,position,mask,*z=next(it)
            assert (which,step,position)==(seed,t,i) and len(z)==len(ARMS)+2*len(LIMITED)
            p=z[:len(ARMS)]
            g=z[len(ARMS):-len(LIMITED)]
            v=z[-len(LIMITED):]
            assert all(type(r)==int and 0<=r<k for r in p+v)
            rows.append((mask,p,g,v))
            target=truth[i]
            score={a:int((old[e],new[e])==(old[target],new[target])) for a,e in zip(ARMS,p,strict=True)}
            block.append(dict(site=target if k==77 else DOMAIN[target],intent=target,changed=old[target]!=new[target],
                         early=t<4,flags=mask,joint=score,fine={a:int(target==e) for a,e in zip(ARMS,p,strict=True)}))
        for a in ARMS:
            validate(a,len(batch),t,rows)
        outcome.extend(block)
        history.append(dict(n=len(batch),joint={a:sum(r["joint"][a] for r in block) for a in ARMS}))
    return outcome,history


def compute(events,parts,billed,seed,used):
    assert len(events)==7
    selected=Counter()
    for t,b in enumerate(stream(seed)):
        name=f"{seed}_{t}"
        for a in ARMS:
            n=len(b) if a=="all" or not t else len(b)//5
            if a=="all" or not t:
                budget(parts,billed,used,a,name+"_all",n)
            if a!="all":
                budget(parts,billed,used,a,name+("_"+a if t else "")+"_short",len(b))
                if t:
                    budget(parts,billed,used,a,name+"_"+a+"_extra",n)
            selected[a]+=n
            info=events[t][a]
            assert info["retained"]==selected[a] and 0<=info["mass"]<=info["proposed"]+1.e-7
            for k in ("learn","select","allocate"):
                used[a][k]+=info[k]
            used[a]["state"]=max(used[a]["state"],info["archive"]+info["params"]*4)
    assert len(set(selected[a] for a in LIMITED))==1


def calculate(rows,key,group="site"):
    return stats([dict(site=r[group],stratum=0,**r[key]) for r in rows],ARMS,PAIRS,800)


def analyze(it,w,cost,parts,billed):
    truth=labels(w)
    used={a:Counter() for a in ARMS}
    data=[]
    runs=[]
    for i,seed in enumerate(SEEDS):
        if corpus(seed)!=w:
            continue
        events=cost["updates"][i]
        values,h=path(seed,it,events,truth)
        assert len(values)==SIZE[w]
        compute(events,parts,billed,seed,used)
        runs.append(dict(seed=seed,steps=h,correct={a:sum(r["joint"][a] for r in values) for a in ARMS}))
        data.extend(values)
    for a,b in used.items():
        b["seconds"]=b["forward"]+b["learn"]+b["select"]
        b["ratio"]=b["tokens"]/used["all"]["tokens"]
    result={z:calculate(data,z) for z in ("joint","fine")}
    for k in ("early","changed"):
        result[k]=calculate([r for r in data if r[k]],"joint")
        result["late" if k=="early" else "retained"]=calculate([r for r in data if not r[k]],"joint")
    if w=="moving":
        result["sensitivity"]=calculate(data,"joint","intent")
    d=result["joint"]["diff"]
    a=used["single"]
    passed=dict(main=all(d["single-"+k][1]>0 for k in ("keep","rewrite")) and d["single-all"][1]>=-.01
                and a["ratio"]<=.45 and a["seconds"]<used["all"]["seconds"],
                separate=d["single-scalar"][1]>0,
                simplify=d["single-joint"][1]>=-.0025 and a["allocate"]<used["joint"]["allocate"])
    overlap={p:sum(int(r["flags"]&(1<<j)!=0 and r["flags"]&(1<<(len(LIMITED)-1))!=0)
                   for r in data) for j,p in enumerate(LIMITED)}
    return dict(summary=result,usage=used,orders=runs,overlap=overlap,passed=passed)


def score(rows,cost):
    parts={p["name"]:p for p in cost["parts"]}
    assert len(cost["updates"])==len(SEEDS) and len(parts)==len(cost["parts"])
    it=iter(rows)
    billed=set()
    out={w:analyze(it,w,cost,parts,billed) for w in WORLDS}
    assert next(it,None) is None and billed==set(parts)
    return dict(worlds=out,passed={k:all(v["passed"][k] for v in out.values()) for k in out["bank"]["passed"]})


if __name__=="__main__":
    save_or_check(HERE,score)
