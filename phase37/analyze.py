"""Run only after termination. Score frozen status bindings by actual program execution."""
from collections import defaultdict,Counter
import json
import gzip
from pathlib import Path
import random
from context import HERE,DOMAINS,SITES,environment,plan,prior,phase,decisions


def write(path,rows):
    with gzip.open(path,"wt") as f:
        for row in rows:
            f.write(json.dumps(row,separators=(",",":"))+"\n")


def performance(rows):
    arms=list(rows[0]["ok"])
    return {"n":len(rows),"changed":sum(r["changed"] for r in rows),
            "correct":{a:sum(r["ok"][a] for r in rows) for a in arms},
            "help":{a:sum(r["ok"][a] and not r["ok"]["local"] for r in rows) for a in arms},
            "harm":{a:sum(not r["ok"][a] and r["ok"]["local"] for r in rows) for a in arms}}


def paired(rows,main,ref,seed=370):
    totals=defaultdict(lambda:defaultdict(lambda:[0,0]))
    for r in rows:
        c=totals[r["domain"],r["kind"]][r["index"]]
        c[0]+=int(r["ok"][main])-int(r["ok"][ref])
        c[1]+=1
    strata=[list(s.values()) for s in totals.values()]
    def diff(sample):
        return sum(i for i,n in sample)/sum(n for i,n in sample)
    rng=random.Random(seed)
    rep=sorted(diff([p for s in strata for p in rng.choices(s,k=len(s))]) for _ in range(4000))
    return [diff([p for s in strata for p in s]),rep[99],rep[3899]]


def programs():
    return {(d["domain"],d["sequence"],d["stage"]):d["action"]
            for d in map(json.loads,(phase(27)/"proposals.jsonl").read_text().splitlines())}


def execute(actions,domain,seq,tag,site,truth,bindings):
    history=prior.history
    base=prior.base
    for stage in (SITES.index(site)%2,SITES.index(site)%2+2):
        action=actions[domain,seq,stage]
        valid=base.valid(dict(action=action,when=[["valid"]]),domain)
        goal=history.vocabulary.task_spec(domain,seq,stage)[2]
        goal[1]=truth
        table=history.make_rows(domain,seq,f"{tag}/{site}/{stage}")
        target=history.stream.score(goal,base.DOMAINS[domain][0],table)
        predicted={}
        for status in set(bindings.values()):
            program=base.empty(domain)
            if valid:
                program["default"]=history.vocabulary.bind(action,status)
            predicted[status]=base.answer(program,dict(request="",rows=table))
        yield stage,{arm:predicted[v]==target for arm,v in bindings.items()}


def main():
    meta=json.loads((HERE/"complete.json").read_text())
    assert meta["streams"]==72 and meta["read"]==6912 and meta["sites"]==8640
    groups=defaultdict(list)
    for r in map(json.loads,(HERE/"actions.jsonl").read_text().splitlines()):
        groups[r["domain"],r["index"]].append(r)
    assert len(groups)==72
    progs=programs()
    rows,edits,calls=[],[],[]
    for domain,index,seq in plan():
        events=list(environment(domain,index,seq))
        readings=json.loads((HERE/f"read-{domain}-{index}.json").read_text())
        assert len(readings)==96
        for i,rec in enumerate(readings):
            cycle,step=divmod(i,6)
            ev=events[cycle]
            s=ev["order"][step]
            assert (rec["domain"],rec["index"],rec["step"],rec["cycle"],rec["site"])==(domain,index,step,cycle,s)
            calls.append(dict(**rec,participation_ok=(s in ev["members"])==rec["parsed"]["participates"],
                              status_ok=rec["parsed"]["status"]==ev["current"][s]))
        expected=[(e["cycle"],step,s) for e in events[8:] for step in range(5)
                  for s in SITES if s not in e["order"][:step+1]]
        records=groups[domain,index]
        assert [(r["cycle"],r["step"],r["target"]) for r in records]==expected
        for r in records:
            cycle,step,s=r["cycle"],r["step"],r["target"]
            assert decisions(r,r.get("frozen"),r.get("learned"))==(r["decisions"],r["conflict"])
            ev=events[cycle]
            truth=ev["current"][s]
            tag=f"37/{index}/{cycle}/{step}"
            for stage,ok in execute(progs,domain,seq,tag,s,truth,r["decisions"]):
                rows.append(dict(domain=domain,index=index,kind=prior.regime(seq),site=s,cycle=cycle,
                                 step=step,stage=stage,changed=truth!=ev["old"][s],conflict=r["conflict"],ok=ok))
            edits.append(dict(**r,truth=truth))
    assert len(rows)==17280 and len(calls)==meta["read"]
    assert sum(r["conflict"] for r in edits)==meta["conflict"]
    assert sum(r["info"] is not None for r in edits)==meta["eligible"]
    costs=dict(meta,**{k:sum(c[k] for c in calls) for k in ("nin","nout","participation_ok","status_ok")})
    summary={"cost":costs,"all":performance(rows)}
    for key in ("domain","kind","conflict","changed"):
        summary[key]={str(v):performance([r for r in rows if r[key]==v]) for v in sorted({r[key] for r in rows})}
    summary["paired"]={a:paired(rows,"selective",a) for a in rows[0]["ok"] if a!="selective"}
    for name,refs in (("original",("local","nearest")),("additional",("vote","frozen"))):
        summary[name]=all(summary["paired"][a][1]>0 for a in refs)
    dest=HERE/"export"
    dest.mkdir(exist_ok=True)
    write(dest/"queries.jsonl.gz",rows)
    write(dest/"calls.jsonl.gz",calls)
    write(dest/"bindings.jsonl.gz",edits)
    (dest/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({k:summary[k] for k in ("cost","all","paired","original","additional")}))


if __name__=="__main__":
    main()
