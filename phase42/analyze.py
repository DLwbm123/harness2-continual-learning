"""Post-exit numerical execution, streaming replay and paired comparisons."""
import gzip
import json
import sys
from collections import defaultdict
from source import HERE,phase,load,plan,environment,prior,DOMAINS,SITES
from posterior import rollout,MODE,VOTE,base,WIDTH

prev=load(phase(40)/"analyze.py","replay40")
programs=prev.helper.programs
execute=prev.helper.execute
performance=prev.performance
compare=prev.comparisons
write=prev.helper.write
CORE=("local","nearest","recent","dual")
ADDED=("state","filter_memory","stationary","frequency","filter_adapter")


def key(x):
    return {k:x[k] for k in ("domain","index","cycle","step","form","site","initial",
                              "parsed","match","nin","nout","seed",*VOTE)}


def score(calls,expected,tag="42",namespace="42-eval",schedule=plan,generate=environment,
          flow=rollout):
    actions=programs()
    branches=[]
    joined=[]
    records=[]
    observed=list(map(key,calls))
    decisions=iter(flow(observed))
    number=0
    for d,i,k,form in schedule():
        seq=observed[number:number+96]
        assert len(seq)==96
        number+=96
        events=list(generate(d,i,k,namespace))
        for idx,c in enumerate(seq):
            cycle,step=divmod(idx,6)
            ev=events[cycle]
            s=ev["order"][step]
            assert (d,i,form,cycle,step,s,ev["initial"])==tuple(c[a] for a in
                    ("domain","index","form","cycle","step","site","initial"))
            assert c["parsed"]["status"] in DOMAINS[d]
            assert all(type(c[a]) is bool for a in VOTE)
            if c["match"]:
                assert c["dual"]==c["memory"]
            else:
                assert c["dual"]==c["adapter"] and c["memory"]==c["frozen"]
            joined.append(dict(**c,truth=s in ev["members"],status_ok=c["parsed"]["status"]==ev["current"][s]))
        for cycle,ev in enumerate(events[8:],8):
            for step in range(5):
                for s in SITES:
                    if s in ev["order"][:step+1]:
                        continue
                    r=next(decisions)
                    assert r==next(expected)
                    assert (d,i,form,cycle,step,s)==tuple(r[a] for a in
                        ("domain","index","form","cycle","step","target"))
                    assert all(v in DOMAINS[d] for v in r["decisions"].values())
                    truth=ev["current"][s]
                    branches.append(r)
                    for stage,ok in execute(actions,d,k,f"{tag}/{i}/{cycle}/{step}",s,truth,r["decisions"]):
                        records.append(dict(domain=d,index=i,form=form,cycle=cycle,kind=prior.regime(k),
                                            early=r["early"],changed=truth!=ev["old"][s],
                                            step=step,stage=stage,site=s,ok=ok))
    assert next(decisions,None) is None and next(expected,None) is None
    assert number==len(calls)==len(joined)
    assert len(branches)*2==len(records)==number//96*240
    return joined,branches,records


def summarize(calls,branches,records,info,seed=420,main="filter",refs=CORE+ADDED):
    arms=list(records[0]["ok"])
    assert len(calls)==info["read"] and len(branches)==info["bindings"]
    report=dict(total=performance(records),cost=info)
    report["paired"]=compare(records,main,[a for a in arms if a!=main],seed)
    def test(controls):
        return all(report["paired"][c][1]>0 for c in controls)
    report["passed"]=dict(primary=test(CORE),semantic=test(["state"]),
                          parameters=test(["state","filter_memory"]),restart=test(["stationary"]))
    report["transitions"]={a:dict(
        different_sites=sum(x["decisions"][main]!=x["decisions"][a] for x in branches),
        fixed=sum(r["ok"][main] and not r["ok"][a] for r in records),
        broken=sum(r["ok"][a] and not r["ok"][main] for r in records)) for a in refs}
    for k in ("kind","early","changed","form","domain","cycle","step"):
        report[k]={str(v):performance([r for r in records if r[k]==v]) for v in sorted({r[k] for r in records})}
    for k,test in (("new_language",lambda r:r["form"]>=7),
                   ("seen_language",lambda r:r["form"]<3),
                   ("new_domain",lambda r:r["domain"]!="ledger"),
                   ("stable",lambda r:r["kind"]=="stable"),
                   ("regroup",lambda r:r["kind"]=="regroup"),
                   ("random",lambda r:r["kind"]=="random")):
        subset=[r for r in records if test(r)]
        if not subset:
            continue
        t=report[k]=performance(subset)
        t["effects"]=compare(subset,main,list(refs),seed)
    def accuracy(g):
        return dict(n=len(g),matched=sum(c["match"] for c in g),status=sum(c["status_ok"] for c in g),
                    correct={a:sum(c[a]==c["truth"] for c in g) for a in VOTE})
    report["calls"]=accuracy(calls)
    report["extraction"]={str(k):accuracy([c for c in calls if c["form"]==k]) for k in sorted({c["form"] for c in calls})}
    return report


def main():
    replay=sys.argv[1:]==["replay"]
    root=HERE/"recorded" if replay else HERE
    if replay:
        expected_summary=json.loads((root/"summary.json").read_text())
        info=expected_summary["cost"]
        with gzip.open(root/"calls.jsonl.gz","rt") as f:
            calls=list(map(json.loads,f))
        with gzip.open(root/"bindings.jsonl.gz","rt") as f:
            expected=list(map(json.loads,f))
    else:
        info=json.loads((HERE/"complete.json").read_text())
        calls=list(map(json.loads,(root/"calls.jsonl").read_text().splitlines()))
        expected=list(map(json.loads,(root/"decisions.jsonl").read_text().splitlines()))
    assert all(abs(a-b)<1e-8 for a,b in zip(info["size_prior"],
        [sum(w for w,m in zip(base(),WIDTH) if m==k) for k in range(1,7)],strict=True))
    assert len(calls)==13824 and len(expected)==17280
    joined,branches,records=score(calls,iter(expected))
    report=summarize(joined,branches,records,info)
    if replay:
        assert report==expected_summary
    else:
        dest=HERE/"export"
        dest.mkdir(exist_ok=True)
        for name,data in (("calls",joined),("bindings",branches),("queries",records)):
            write(dest/(name+".jsonl.gz"),data)
        (dest/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["total"]["correct"],report["paired"],report["passed"])


if __name__=="__main__":
    main()
