"""After scoring only: separate semantic errors from the frozen propagation rule."""
import gzip
import json
from collections import Counter,defaultdict
from analyze import HERE,plan,environment,rollout,helper,prior

# This diagnostic cannot run in the learning path. It needs adjudicated published rows.
def main():
    root=HERE/"recorded"
    with gzip.open(root/"calls.jsonl.gz","rt") as f:
        streams=defaultdict(list)
        for c in map(json.loads,f):
            streams[c["domain"],c["index"]].append(c)
    programs=helper.programs()
    with gzip.open(root/"bindings.jsonl.gz","rt") as fp:
        actual=map(json.loads,fp)
        rows=[]
        changes=defaultdict(Counter)
        for d,i,seq,form in plan():
            group=streams[d,i]
            events=list(environment(d,i,seq,"40-eval"))
            for c in group:
                c["oracle_seen"]=c["truth"]
            for r in rollout(group,("oracle_seen",)):
                b=next(actual)
                assert (d,i,r["cycle"],r["step"],r["target"])==(b["domain"],b["index"],b["cycle"],b["step"],b["target"])
                cycle,step,site=r["cycle"],r["step"],r["target"]
                ev=events[cycle]
                assert site not in ev["order"][:step+1]
                options=b["decisions"]|{"oracle_seen":r["decisions"]["oracle_seen"]}
                refs=("memory","adapter","recent","shared","oracle_seen")
                for k in refs:
                    if options[k]!=options["dual"]:
                        changes[k]["different_sites"]+=1
                for _,ok in helper.execute(programs,d,seq,f"40/{i}/{cycle}/{step}",site,ev["current"][site],options):
                    rows.append((prior.regime(seq),ok))
                    for k in refs:
                        changes[k]["fixed_by_dual"]+=int(ok["dual"] and not ok[k])
                        changes[k]["broken_by_dual"]+=int(ok[k] and not ok["dual"])
        assert next(actual,None) is None
    summary=json.loads((root/"summary.json").read_text())["total"]
    assert len(rows)==summary["n"] and all(sum(ok[k] for _,ok in rows)==v for k,v in summary["correct"].items())
    result=dict(transitions={k:dict(v) for k,v in changes.items()},observed_scope_oracle={})
    for kind in ("all","stable","regroup","random"):
        subset=[ok for name,ok in rows if name==kind or kind=="all"]
        result["observed_scope_oracle"][kind]=dict(n=len(subset),correct=sum(o["oracle_seen"] for o in subset),
                                                    dual=sum(o["dual"] for o in subset))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
