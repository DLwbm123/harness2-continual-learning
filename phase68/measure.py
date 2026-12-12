"""Offline scoring. A row identity is a position in stage 58's fixed archive, not a text hash."""
from scheme import ROOT,HERE,SEEDS,ARMS,POLICIES,ABLATE,draw,budget,sequence
from collections import Counter
import json
import sys
sys.path.insert(0,str(ROOT/"phase58"))
from analysis58 import offline,stats,plans

PAIRS=tuple(("projected",k) for k in ARMS if k!="projected")+(("margin","random"),("margin","all"))


def prepare(where):
    path=ROOT/"runs"/where.name
    rows=list(map(json.loads,(path/"decisions.jsonl").read_text().splitlines()))
    return rows,json.loads((path/"complete.json").read_text())


def used(row,a):
    return bool(row["use"]&(1<<ARMS.index(a)))


def validity(batch,seed,t,ref,tables,info):
    assert all(r["seed"]==seed and r["step"]==t and 0<=r["use"]<1<<len(ARMS) for r in batch)
    dev=t==7
    keys={"seed","step","idx","p","q","use"}|(set() if dev else {"label"})
    assert all(set(r)==keys and len(r["p"])==len(r["q"])==len(ARMS) and
               all(type(i)==int and 0<=i<77 for i in r["p"]+r["q"]) for r in batch)
    for j,a in enumerate(ARMS):
        shown=[i for i,r in enumerate(batch) if used(r,a)]
        n=len(batch)//5 if dev else budget(len(batch),t,a)
        assert len(shown)==n
        assert all(r["p"][j]==r["q"][j] for r in batch if not used(r,a))
        if not dev:
            assert info[a]["n"]==n
            if info[a]["loss"] is not None:
                early,late=info[a]["loss"]
                assert 0<=late<=early+max(.0001,.00001*early)
            if a=="random":
                assert shown==draw(len(batch),t,seed)
            if a in ABLATE:
                assert all(used(r,a)==used(r,"projected") for r in batch)
            for r in batch:
                b=r["label"][j]
                if used(r,a):
                    assert 0<=b<77 and tables[t][b]==tables[t][ref[r["idx"]]]
                else:
                    assert b==-1
    if not dev:
        assert all(len(r["label"])==len(ARMS) for r in batch)
        assert all(len({r["label"][ARMS.index(a)] for a in ("anchor","hard","projected")})==1 for r in batch)
        if not t:
            assert all(len(set(r["p"]+r["q"]))==1 for r in batch)


def flags(batch,t,ref,tables,which):
    prev,new=tables[t],tables[t+1]
    output=[]
    for r in batch:
        y=ref[r["idx"]]
        choices=dict(zip(ARMS,r[which],strict=True))
        output.append(dict(site=y,stratum=0,changed=prev[y]!=new[y],
                      fine={a:u==y for a,u in choices.items()},
                      joint={a:(prev[u],new[u])==(prev[y],new[y]) for a,u in choices.items()}))
    return output


def summarize(items,key="joint"):
    return stats([dict(site=r["site"],stratum=0,**r[key]) for r in items],ARMS,PAIRS,680)


def counts(items,key="joint"):
    return {a:sum(r[key][a] for r in items) for a in ARMS}


def usage(cost):
    parts=cost["parts"]
    by={p["name"]:p for p in parts}
    assert len(by)==len(parts)==len(SEEDS)*len(ARMS)*2
    use={}
    for a in ARMS:
        first=[by[f"{s}_{a}"] for s in SEEDS]
        later=[by[f"{s}_{a}_again"] for s in SEEDS]
        assert all(p["n"]==924 for p in first) and all(p["n"]==184 for p in later)
        use[a]={label:{k:sum(p[k] for p in group) for k in ("n","tokens","seconds")}
                for label,group in (("short",first),("mixed",first+later))}
    return use


def score(rows,cost):
    archive=list(map(json.loads,(ROOT/"phase58"/"recorded"/"decisions.jsonl").read_text().splitlines()))
    labels=[r["target"] for r in archive]
    tr,dev=labels[:9048],labels[9048:]
    assert len(rows)==9972*len(SEEDS) and len(tr)==9048 and len(dev)==924
    assert len(cost["replays"])==len(SEEDS) and all(n==12 for n in Counter(dev).values())
    hold,mixed,history=[],[],[]
    picked=Counter()
    quality=Counter()
    overlap=Counter()
    detail=[]
    cursor=0
    for seed,run in zip(SEEDS,cost["replays"],strict=True):
        tables=plans(seed)
        assert seed==run["seed"] and len(run["updates"])==7
        timeline=[]
        accumulated=Counter()
        for t,ids in enumerate(sequence(seed)):
            block=rows[cursor:cursor+len(ids)]
            cursor+=len(block)
            assert [r["idx"] for r in block]==ids
            info=run["updates"][t]
            validity(block,seed,t,tr,tables,info)
            for j,a in enumerate(ARMS):
                accumulated[a]+=info[a]["n"]
                assert accumulated[a]==info[a]["seen"]
                picked[a]+=info[a]["n"]
                quality[a]+=sum(r["label"][j]==tr[r["idx"]] for r in block)
                overlap[a]+=sum(used(r,"projected") and used(r,a) for r in block)
            timeline.extend(flags(block,t,tr,tables,"q"))
        assert len(timeline)==9048
        history.extend(timeline)
        last=rows[cursor:cursor+len(dev)]
        cursor+=len(last)
        assert [r["idx"] for r in last]==list(range(924))
        validity(last,seed,7,dev,tables,None)
        final=flags(last,6,dev,tables,"p")
        cascade=flags(last,6,dev,tables,"q")
        hold.extend(final)
        mixed.extend(cascade)
        detail.append(dict(seed=seed,short=counts(final),mixed=counts(cascade),pre=counts(timeline),
                           fine=counts(final,"fine")))
    out=dict(joint=summarize(hold),fine=summarize(hold,"fine"),mixed=summarize(mixed),
             pre=summarize(history),pre_fine=summarize(history,"fine"),
             changed=summarize([r for r in hold if r["changed"]]),
             retained=summarize([r for r in hold if not r["changed"]]))
    low=lambda k,a:out[k]["diff"]["projected-"+a][1]
    gates=dict(primary=all(low("joint",a)>0 for a in ("margin","random")) and low("pre","margin")>=-.01,
               full=low("joint","all")>=-.01)
    for a in ("global","residual",*ABLATE):
        gates["over_"+a]=low("joint",a)>0
    return dict(summary=out,passed=gates,seeds=detail,acquired=dict(picked),quality=dict(quality),
                common=dict(overlap),usage=usage(cost))


if __name__=="__main__":
    offline(HERE,score,prepare)
