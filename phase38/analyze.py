"""Compare the stored choices after inference has exited, under partial identifiability."""
from collections import defaultdict
import json
import random
from bulletins import HERE,evaluation_keys,partition,kind_seq,prior


ARMS=["frozen","naive-864","identified-864","naive-1728","identified-1728"]


def stats(rows):
    yt=sum(row["truth"] for row in rows)
    result=dict(n=len(rows),positive=yt)
    for a in ARMS:
        fp=sum(r[a] and not r["truth"] for r in rows)
        fn=sum(not r[a] and r["truth"] for r in rows)
        result[a]=dict(correct=len(rows)-fp-fn,fp=fp,fn=fn)
    return result


def paired(rows,ref):
    grouped=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for r in rows:
        t=grouped[r["kind"],r["form"]][r["index"]]
        t[0]+=int(r["identified-1728"]==r["truth"])-int(r[ref]==r["truth"])
        t[1]+=1
    strata=[list(g.values()) for g in grouped.values()]
    rng=random.Random(380)
    def calc(sample):
        return sum(p for p,n in sample)/sum(n for p,n in sample)
    boots=sorted(calc([v for g in strata for v in rng.choices(g,k=len(g))]) for _ in range(4000))
    return [calc([v for g in strata for v in g]),boots[99],boots[3899]]


def main():
    meta=json.loads((HERE/"complete.json").read_text())
    rows=list(map(json.loads,(HERE/"decisions.jsonl").read_text().splitlines()))
    assert meta["nval"]==len(rows)==2592 and meta["ntrain"]==1728
    observed=[r for group in partition(18,45) for r in group]
    for r,obs,(index,cycle,site,truth) in zip(rows,observed,evaluation_keys(),strict=True):
        assert (r["index"],r["cycle"],r["site"])==(index,cycle,site)
        assert all(type(r[k])==bool for k in ARMS)
        assert obs["identified"] in (None,truth)
        r.update(truth=truth,kind=prior.regime(kind_seq(index)),ambiguous=obs["identified"] is None)
    unknown=[r for r in rows if r["ambiguous"]]
    summary={"cost":meta,"all":stats(rows),"ambiguous":stats(unknown)}
    for k in range(3):
        sub=[r for r in rows if r["form"]==k]
        summary[str(k)]=dict(all=stats(sub),ambiguous=stats([r for r in sub if r["ambiguous"]]))
    summary["paired"]={k:paired(unknown,k) for k in ("frozen","naive-1728")}
    summary["passed"]=all(c[1]>0 for c in summary["paired"].values())
    export=HERE/"export"
    export.mkdir(exist_ok=True)
    (export/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (export/"decisions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    print(summary["paired"])


if __name__=="__main__":
    main()
