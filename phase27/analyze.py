"""Score the four arms at the final delivery and procedure levels."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys
import experiment as study

def main(src,dst):
    rows=[]
    counts=defaultdict(Counter)
    pairs=defaultdict(dict)
    for p in sorted(src.glob("*/*/*/outcome.json")):
        r=json.loads(p.read_text())
        domain,seq,task,arm=(r[k] for k in ("domain","sequence","task","arm"))
        target=study.vocabulary.task_spec(domain,seq,task)[2]
        clean=r["exit"]==0 and not r["modified"]
        def status(answer):
            if not clean: return "rejected"
            if answer is None: return "missing"
            return "correct" if answer==r["expected"] else "wrong"
        agent=status(r["answer"])
        final=status(r["runtime_answer"] if r["runtime_attempt"] else r["answer"])
        write=json.loads((p.parent.parent/"writes.json").read_text())[str(task)][arm]
        event_counts=Counter()
        for line in (p.parent/"events.jsonl").read_text().splitlines():
            try: event=json.loads(line)
            except ValueError: continue
            if event.get("type")=="step_finish":
                event_counts["steps"]+=1
                tokens=event.get("part",{}).get("tokens",{})
                for key in ("input","output","reasoning"):
                    event_counts[key+"_tokens"]+=tokens.get(key,0)
        prog=r["installed"]==r["expected"]
        row=dict(domain=domain,sequence=seq,task=task,arm=arm,agent=agent,final=final,exact_write=write==target,
                 missing_write=write is None,exact_selected=r["action"]==target,program_correct=prog,
                 coincidence=prog and r["action"]!=target,receipt=bool(r["receipts"]),
                 recovery=r["runtime_attempt"],seconds=r["seconds"],runtime_seconds=r["runtime_seconds"],**event_counts)
        c=counts[arm]
        c.update({k:row[k] for k in ("exact_write","missing_write","exact_selected","program_correct","coincidence","receipt","seconds","runtime_seconds")})
        c["agent_"+agent]+=1
        c["final_"+final]+=1
        if r["runtime_attempt"]: c["recovery_"+final]+=1
        c.update(event_counts)
        key=(domain,seq,task)
        assert arm not in pairs[key]
        pairs[key][arm]=int(final=="correct")
        rows.append(row)
    assert len(rows)==192 and len(pairs)==48 and all(set(v)==set(study.ARMS) for v in pairs.values())
    deltas={}
    for new,ref in [("d","c"),("d","b"),("b","a")]:
        groups=[[mean(pairs[d,s,j][new]-pairs[d,s,j][ref] for j in (2,3)) for s in range(80,88)] for d in ("ledger","warehouse","support")]
        rng=random.Random(927)
        boot=sorted(mean(v for g in groups for v in rng.choices(g,k=8)) for _ in range(4000))
        deltas[new+"-"+ref]=[mean(map(mean,groups)),boot[99],boot[3899]]
    calls=[json.loads(l) for l in (src/"calls.jsonl").read_text().splitlines()]
    result=dict(arms=counts,paired=deltas,routing=dict(calls=len(calls),**{k:sum(r[k] for r in calls) for k in ("input_tokens","output_tokens")}))
    dst.mkdir(exist_ok=True,parents=True)
    (dst/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    (dst/"sessions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
