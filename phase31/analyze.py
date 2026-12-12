from collections import Counter,defaultdict
from datetime import date
import json
from pathlib import Path
import random
from statistics import mean
import sys


def main(src,dst):
    rows,edits=[],[]
    stats=defaultdict(Counter)
    events=defaultdict(Counter)
    costs=defaultdict(Counter)
    pairs=defaultdict(dict)
    for p in sorted(src.glob("*/*/results.json")):
        obj=json.loads(p.read_text())
        for r in obj["rows"]:
            rows.append(r)
            c=stats[r["arm"]]
            c[r["timing"]]+=r["correct"]
            if r["timing"]!="other":
                c["correct"]+=r["correct"]
                c["exact"]+=r["exact"]
                pairs[r["domain"],r["sequence"],r["query"]][r["arm"]]=int(r["correct"])
        for e in obj["edits"]:
            edits.append(e)
            a,b=e["parsed"],e["expected"]
            c=events[e["arm"]]
            c.update(exact=a==b,used_quote=e["used_quote"],invalid=a is None)
            c[e["kind"]+"_error"]+=a!=b
            if a:
                c["approval_error"]+=a[0]!=b[0]
                if a[0] and b[0]:
                    d=(date.fromisoformat(a[1])-date.fromisoformat(b[1])).days
                    c.update(date_error=d!=0,early_one=d==-1,late_one=d==1,status_error=a[2]!=b[2])
        for kind in ("direct","structured"):
            for path in p.parent.glob(kind+"-*.json"):
                u=json.loads(path.read_text())["usage"]
                costs[kind].update(calls=1,input_tokens=u["prompt_tokens"],output_tokens=u["completion_tokens"])
    assert len(edits)==288 and len(rows)==936 and len(pairs)==288 and all(len(x)==3 for x in pairs.values())
    deltas={}
    for ref in ("direct","guess"):
        groups=[[mean(pairs[d,s,i]["compiled"]-pairs[d,s,i][ref] for i in range(12)) for s in range(80,88)]
                for d in ("ledger","warehouse","support")]
        rng=random.Random(931)
        boot=sorted(mean(v for g in groups for v in rng.choices(g,k=8)) for _ in range(4000))
        deltas[ref]=[mean(map(mean,groups)),boot[99],boot[3899]]
    for line in (src/"calls.jsonl").read_text().splitlines():
        r=json.loads(line)
        costs["routing"].update(calls=1,input_tokens=r["input_tokens"],output_tokens=r["output_tokens"])
    dst.mkdir(exist_ok=True,parents=True)
    (dst/"summary.json").write_text(json.dumps(dict(arms=stats,edits=events,paired=deltas,costs=costs),indent=2)+"\n")
    for name,data in (("queries",rows),("edits",edits)):
        (dst/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in data))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
