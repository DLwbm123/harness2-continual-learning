"""Post-exit scoring. Only this file asks for held-out participant membership."""
import json
import random
from collections import defaultdict
from corpus import HERE,groups,prior,kind_seq

ARMS=["base","dictionary3","adam_live","single3","shared3","paired3","live"]
HISTORY=[f"{arm}{step}" for step in (1,2,3) for arm in ("adam","dictionary","paired","single","shared")]


def summary(rows,arms=ARMS):
    result=dict(n=len(rows),positive=sum(r["truth"] for r in rows),matches=sum(r["matched3"] for r in rows))
    for a in arms:
        fp=sum(r[a] and not r["truth"] for r in rows)
        fn=sum(not r[a] and r["truth"] for r in rows)
        result[a]=dict(correct=len(rows)-fp-fn,fp=fp,fn=fn)
    return result


def paired(rows,ref,seed=390):
    grouped=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for r in rows:
        t=grouped[r["kind"],r["form"]][r["index"]]
        t[0]+=int(r["live"]==r["truth"])-int(r[ref]==r["truth"])
        t[1]+=1
    strata=[list(g.values()) for g in grouped.values()]
    rng=random.Random(seed)
    def calc(sample):
        return sum(p for p,n in sample)/sum(n for p,n in sample)
    boots=sorted(calc([v for g in strata for v in rng.choices(g,k=len(g))]) for _ in range(4000))
    return [calc([v for g in strata for v in g]),boots[99],boots[3899]]


def main():
    meta=json.loads((HERE/"complete.json").read_text())
    raw=list(map(json.loads,(HERE/"decisions.jsonl").read_text().splitlines()))
    assert len(raw)==meta["test"]==3456 and meta["visits"]==1728
    keys=(r for i in range(30,66) for g in groups(i,include_truth=True) for r in g)
    for r,t in zip(raw,keys,strict=True):
        assert all(t[k]==r[k] for k in ("index","site","form","cycle"))
        assert all(type(r[k])==bool for k in ARMS+HISTORY)
        assert t["identified"] in (None,t["truth"])
        r.update(kind=prior.regime(kind_seq(r["index"])),truth=t["truth"],ambiguous=t["identified"] is None)
    rows=[r for r in raw if r["form"]<3]
    unknown=[r for r in rows if r["ambiguous"]]
    s=dict(meta=meta,all=summary(rows),primary=summary(unknown),
           cache_matches={name:sum(r[name]==r[arm] for r in raw)
                          for name,arm in (("live","paired3"),("adam_live","adam3"))})
    for form in range(4):
        g=[r for r in raw if r["form"]==form]
        s[str(form)]=dict(all=summary(g),ambiguous=summary([r for r in g if r["ambiguous"]]),history=summary(g,HISTORY))
    s["paired"]={name:paired(unknown,name) for name in ARMS if name!="live"}
    s["passed"]=all(s["paired"][arm][1]>0 for arm in ("base","adam_live"))
    export=HERE/"export"
    export.mkdir(exist_ok=True)
    (export/"summary.json").write_text(json.dumps(s,indent=2)+"\n")
    (export/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in raw))
    print(s["primary"],s["paired"])


if __name__=="__main__":
    main()
