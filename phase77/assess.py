"""After all runs, check the observed selections, deployment accounting and withheld success separately."""
from plan77 import ARMS,ADAPT,HERE,stage,policy,groups,WORLDS,random
from collections import Counter,defaultdict
import sys
import json
sys.path.insert(0,str(stage(69)))
from multisource import DOMAIN,revisions
from catalog import plans
from analysis58 import stats
from analysislib import save_or_check,interval

PAIRS=tuple(("paired",a) for a in ARMS if a!="paired")+(("fixed","short"),("long","short"))


def compare(rows,key,group="site"):
    return stats([dict(stratum=0,site=r[group],**r[key]) for r in rows],ARMS,PAIRS,770)


def net(rows,key):
    # The service charge is relative to a single first choice, for cascades only.
    z=defaultdict(lambda:[0]*len(ARMS))
    total=Counter()
    for r in rows:
        s=r["site"]
        total[s]+=1
        for j,a in enumerate(ARMS):
            z[s][j]+=100*int(r[key][a])-int(a in r["extra"])
    out={}
    for a,b in PAIRS:
        ii,jj=ARMS.index(a),ARMS.index(b)
        out[a+"-"+b]=interval({0:{s:[(p[ii]-p[jj])/100,total[s]] for s,p in z.items()}},770)
    return out


def anchor(name):
    return "fine" if name=="domain" else "joint"


def jobs(steps,parts):
    out={}
    for a in ARMS:
        loc=[]
        for name,info in steps:
            loc.append(name+("_long" if a=="long" else "_short"))
            if a not in ("long","short") and info["uses"][a]:
                loc.append(info["uses"][a])
        out[a]={key:sum(parts[tag][key] for tag in loc) for key in ("n","tokens","seconds")}
    return out


def reference(world):
    bank=world=="bank"
    tables=plans(580) if bank else revisions() if world=="moving" else [DOMAIN]*8
    with (stage(64 if bank else 69)/"recorded"/"decisions.jsonl").open() as f:
        lines=[json.loads(next(f)) for _ in range(9048 if bank else 14972)]
    groups=[[(r["target"],(r if bank else r[world])["frozen"]) for r in lines if r["step"]==t]
            for t in range(7)]
    assert sum(map(len,groups))==len(lines)
    return groups,tables


def verify(stats,hist):
    for key in ("held","inside"):
        for r in stats[key]:
            n=sum(sum((size+3-i)//4 for size in hist)*r["q"]//20 for i in range(4))
            assert r["n"]==n
            assert 0<=r["win"]<=r["miss"]<=n and 0<=r["loss"]<=n-r["miss"]
    return policy(stats)


def world(it,cost,w,parts,needed):
    grouped,tables=reference(w)
    history=cost["batches"][w]
    assert len(history)==6
    rng=random.Random(770)
    details=[]
    rates=[]
    effects={a:Counter() for a in ARMS[2:]}
    calls=[]
    for t,records in enumerate(grouped):
        key=anchor(w)
        n=len(records)
        old,new=tables[t:t+2]
        batch=[]
        for i,(y,frozen) in enumerate(records):
            tag,step,j,g,*p=next(it)
            assert (tag,step,j)==(w,t,i) and len(p)==len(ARMS)
            assert all(type(x)==int and 0<=x<len(old) for x in p)
            if not t:
                assert g is None and p==[frozen]*len(ARMS)
                continue
            batch.append((y,g,dict(zip(ARMS,p))))
        if not t:
            continue
        name=f"{w}_{t}"
        info=history[t-1]
        calls.append((name,info))
        assert info["t"]==t and info["n"]==n
        q=verify(info["details"],list(map(len,grouped[:t])))
        assert q==info["budget"]
        pick=groups([g for y,g,p in batch],q,rng)
        seen={}
        for k in ("long","short"):
            needed[name+"_"+k]=n
        for a in ARMS[2:]:
            ids=tuple(pick[a])
            if ids and ids not in seen:
                seen[ids]=name+"_"+a
                needed[seen[ids]]=len(ids)
            assert (seen.get(ids) if ids else None)==info["uses"][a]
        extra={a:set(v) for a,v in pick.items()}
        block=[]
        for i,(y,g,p) in enumerate(batch):
            fine={a:y==v for a,v in p.items()}
            joint={a:(old[y],new[y])==(old[v],new[v]) for a,v in p.items()}
            active=[a for a,v in extra.items() if i in v]
            scores=fine if key=="fine" else joint
            same={}
            for a in ARMS[2:]:
                if a not in active:
                    assert p[a]==p["short"]
                else:
                    tag=info["uses"][a]
                    assert same.setdefault(tag,p[a])==p[a]
                    c=effects[a]
                    c["extra"]+=1
                    c["fixed"]+=int(scores[a] and not scores["short"])
                    c["harmed"]+=int(scores["short"] and not scores[a])
                    c["packing"]+=int(p["long"]!=p[a])
            block.append(dict(site=y if w=="bank" else DOMAIN[y],intent=y,joint=joint,fine=fine,
                              extra=active,change=old[y]!=new[y]))
        details.extend(block)
        rates.append(dict(t=t,n=n,q=q,additional={a:len(v) for a,v in extra.items()},
                          correct={a:sum(r[key][a] for r in block) for a in ARMS}))
    usage=jobs(calls,parts)
    for a in ARMS[2:]:
        assert usage[a]["n"]-len(details)==effects[a]["extra"]
    result={k:compare(details,k) for k in ("fine","joint")}
    result["sensitivity"]=compare(details,key,"intent")
    if w!="domain":
        for n,b in (("changed",True),("retained",False)):
            result[n]=compare([r for r in details if r["change"]==b],key)
    diff=result[key]["diff"]
    utility=net(details,key)
    check=dict(short=diff["paired-short"][1]>0 if w=="bank" else diff["paired-short"][1]>=-.01,
               long=diff["paired-long"][1]>=-.01,fixed=diff["paired-fixed"][1]>=-.01,
               tokens=usage["paired"]["tokens"]<usage["fixed"]["tokens"])
    more={a:utility["paired-"+a][1]>0 for a in ("reuse","unpenalized","miss","random")}
    return dict(summary=result,anchor=key,usage=usage,by_time=rates,impact=effects,passed=check,
                net=utility,gains=more,adopt=all(check.values()))


def score(rows,cost):
    assert len(rows)==9048+2*14972
    parts={v["name"]:v for v in cost["parts"]}
    assert len(parts)==len(cost["parts"])
    it=iter(rows)
    needed={}
    worlds={w:world(it,cost,w,parts,needed) for w in WORLDS}
    assert next(it,None) is None
    assert needed=={n:p["n"] for n,p in parts.items()}
    return dict(worlds=worlds,passed=dict(primary=all(w["adopt"] for w in worlds.values()),
                **{t:v["passed"] for t,v in worlds.items()}))


if __name__=="__main__":
    save_or_check(HERE,score)
