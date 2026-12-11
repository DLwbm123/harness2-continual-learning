"""Score final paired records with agent and runtime actions reported separately."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys


def category(value,expected,eligible):
    if not eligible:
        return "rejected"
    if value is None:
        return "missing"
    return "correct" if value==expected else "wrong"


def main(src,dst, *, reference="standard", intervention="combined", primary="agent", seed=917):
    src,dst=Path(src),Path(dst)
    rows=[]
    aggregates=defaultdict(Counter)
    pairs=defaultdict(dict)
    for path in sorted(src.glob("*/*/*/outcome.json")):
        r=json.loads(path.read_text())
        clean=r["exit"]==0 and not r["modified"]
        status=category(r["answer"],r["expected"],clean)
        after=category(r["runtime_answer"] if r["runtime_attempt"] else r["answer"],r["expected"],clean)
        key=(r["domain"],r["sequence"],r["task"])
        assert r["arm"] not in pairs[key]
        pairs[key][r["arm"]]=int((after if primary=="final" else status)=="correct")
        c=aggregates[r["arm"]]
        event_counts=Counter()
        for line in (path.parent/"events.jsonl").read_text().splitlines():
            try:
                event=json.loads(line)
            except ValueError:
                continue
            part=event.get("part",{})
            if event.get("type")=="step_finish":
                event_counts["steps"]+=1
                for k in ("input","output","reasoning"):
                    event_counts[k+"_tokens"]+=part.get("tokens",{}).get(k,0)
        row=dict(domain=key[0],sequence=key[1],task=key[2],arm=r["arm"],agent=status,final=after,
                 program_correct=r["installed"]==r["expected"],audited_correct=bool(status=="correct" and r["answer"] in r["receipts"]),
                 recovered=r["runtime_attempt"],runtime_seconds=r["runtime_seconds"],seconds=r["seconds"],
                 receipt=bool(r["receipts"]),**event_counts)
        rows.append(row)
        c["agent_"+status]+=1
        c["final_"+after]+=1
        if row["recovered"]:
            c["runtime_"+after]+=1
        c.update({k:row[k] for k in ("audited_correct","program_correct","seconds","runtime_seconds","receipt")})
        c.update(event_counts)
    assert len(rows)==192 and len(pairs)==96 and all(len(v)==2 for v in pairs.values())
    groups=[[mean(pairs[d,s,j][intervention]-pairs[d,s,j][reference] for j in range(4))
             for s in range(80,88)] for d in ("ledger","support","warehouse")]
    rng=random.Random(seed)
    boot=sorted(mean(x for g in groups for x in rng.choices(g,k=8)) for _ in range(4000))
    calls=[json.loads(s) for s in (src/"calls.jsonl").read_text().splitlines()]
    result=dict(arms=aggregates,paired=[mean(map(mean,groups)),boot[99],boot[3899]],routing_calls=len(calls),
                routing_tokens={k:sum(r[k] for r in calls) for k in ("input_tokens","output_tokens")})
    dst.mkdir(exist_ok=True,parents=True)
    (dst/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    (dst/"sessions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))


if __name__=="__main__":
    main(*sys.argv[1:])
