"""Independent score pass after local model exit. Replay works from deidentified records."""
import gzip
import json
from collections import defaultdict
import random
import sys
from policy import HERE,phase,prior,load,SITES,DOMAINS,LANG,plan,rollout,environment,BRANCHES

helper=load(phase(37)/"analyze.py","scoring")
performance=helper.performance
WRITES=("frozen","adapter","memory","dual","shared")


def comparisons(rows,main,refs,seed=400):
    # Both numerator and denominator fixed within a stream; share draws across arms.
    strata=defaultdict(lambda:defaultdict(lambda:[0]*(len(refs)+1)))
    for r in rows:
        values=strata[r["domain"],r["form"],r["kind"]][r["index"]]
        for i,name in enumerate(refs):
            values[i]+=int(r["ok"][main])-int(r["ok"][name])
        values[-1]+=1
    groups=[list(v.values()) for v in strata.values()]
    rng=random.Random(seed)
    totals=[sum(t) for t in zip(*(item for group in groups for item in group))]
    samples=[[] for _ in refs]
    for _ in range(4000):
        draw=[item for group in groups for item in rng.choices(group,k=len(group))]
        scores=[sum(col) for col in zip(*draw)]
        for i,data in enumerate(samples):
            data.append(scores[i]/scores[-1])
    out={}
    for i,name in enumerate(refs):
        values=sorted(samples[i])
        out[name]=[totals[i]/totals[-1],values[99],values[3899]]
    return out


def notice_stats(calls):
    def metrics(key):
        fp=sum(c[key] and not c["truth"] for c in calls)
        fn=sum(not c[key] and c["truth"] for c in calls)
        return dict(n=len(calls),correct=len(calls)-fp-fn,fp=fp,fn=fn)
    return dict(n=len(calls),matched=sum(c["match"] for c in calls),
                status_ok=sum(c["status_ok"] for c in calls),
                **{k:metrics(k) for k in WRITES+("json_flag",)})


def score(calls,expected=None):
    lookup=helper.programs()
    rows=[]
    branches=[]
    parsed=[]
    by=defaultdict(list)
    for c in calls:
        by[c["domain"],c["index"]].append({k:c[k] for k in
            ("domain","index","form","cycle","step","site","initial","parsed","seed","nin","nout","match",*BRANCHES)})
    assert len(calls)==13824 and len(by)==144
    for domain,index,seq,form in plan():
        group=by[domain,index]
        assert len(group)==96
        reports=list(rollout(group))
        assert len(reports)==120
        events=list(environment(domain,index,seq,"40-eval"))
        for i,c in enumerate(group):
            cycle,step=divmod(i,6)
            event=events[cycle]
            s=event["order"][step]
            assert (c["site"],c["cycle"],c["step"],c["form"],c["initial"])==(s,cycle,step,form,event["initial"])
            assert all(type(c[k])==bool for k in BRANCHES)
            assert c["parsed"]["status"] in DOMAINS[domain]
            if c["match"]:
                assert c["dual"]==c["memory"]==c["shared"]
            else:
                assert c["dual"]==c["adapter"] and c["memory"]==c["frozen"]
            parsed.append(dict(**c,truth=s in event["members"],json_flag=c["parsed"]["participates"],
                               status_ok=c["parsed"]["status"]==event["current"][s]))
        for r in reports:
            frozen=dict(domain=domain,index=index,form=form,**r)
            if expected is not None:
                assert next(expected)==frozen
            branches.append(frozen)
            cycle,step,site=r["cycle"],r["step"],r["target"]
            event=events[cycle]
            assert site not in event["order"][:step+1]
            truth=event["current"][site]
            tag=f"40/{index}/{cycle}/{step}"
            for stage,ok in helper.execute(lookup,domain,seq,tag,site,truth,r["decisions"]):
                rows.append(dict(domain=domain,index=index,kind=prior.regime(seq),form=form,
                                 cycle=cycle,step=step,site=site,stage=stage,early=r["early"],
                                 changed=truth!=event["old"][site],ok=ok))
    if expected is not None:
        assert next(expected,None) is None
    assert len(rows)==34560 and len(branches)==17280
    return parsed,branches,rows


def summarize(calls,rows,meta):
    stats=dict(total=performance(rows),calls=notice_stats(calls),
               cost=dict(meta,nin=sum(c["nin"] for c in calls),nout=sum(c["nout"] for c in calls)))
    for name in ("domain","kind","form","early","changed"):
        stats[name]={str(v):performance([r for r in rows if r[name]==v]) for v in sorted({r[name] for r in rows})}
    stats["extraction"]={str(k):notice_stats([c for c in calls if c["form"]==k]) for k in LANG}
    for name,criteria in (("new_language",lambda x:x["form"]>=4),
                          ("seen_language",lambda x:x["form"]<=2),
                          ("new_domain",lambda x:x["domain"]!="ledger")):
        g=[r for r in rows if criteria(r)]
        stats[name]=performance(g)
        stats[name]["effects"]=comparisons(g,"dual",["recent","memory","adapter","frozen","shared"])
        stats[name]["extraction"]=notice_stats([c for c in calls if criteria(c)])
    stats["paired"]=comparisons(rows,"dual",[a for a in rows[0]["ok"] if a!="dual"])
    stats["passed"]={k:all(stats["paired"][a][1]>0 for a in refs)
                     for k,refs in (("original",("local","nearest")),("increment",("recent","memory")),
                                    ("both",("memory","adapter")))}
    return stats


def main():
    if sys.argv[1:]==["replay"]:
        with gzip.open(HERE/"recorded"/"calls.jsonl.gz","rt") as f:
            calls=list(map(json.loads,f))
        _,_,rows=score(calls)
        print(performance(rows))
        print(comparisons(rows,"dual",["local","nearest","recent","memory","adapter"]))
        return
    meta=json.loads((HERE/"complete.json").read_text())
    assert (meta["streams"],meta["visits"])==(144,13824)
    calls=list(map(json.loads,(HERE/"calls.jsonl").read_text().splitlines()))
    parsed,branches,rows=score(calls,map(json.loads,(HERE/"decisions.jsonl").read_text().splitlines()))
    stats=summarize(parsed,rows,meta)
    dest=HERE/"export"
    dest.mkdir(exist_ok=True)
    for filename,values in (("calls",parsed),("bindings",branches),("queries",rows)):
        helper.write(dest/f"{filename}.jsonl.gz",values)
    (dest/"summary.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats["paired"],stats["passed"])


if __name__=="__main__":
    main()
