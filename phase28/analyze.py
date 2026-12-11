from collections import Counter,defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys


def main(src,dst):
    arms=defaultdict(Counter)
    scenarios=defaultdict(Counter)
    pair=defaultdict(dict)
    costs=defaultdict(Counter)
    events=Counter()
    rows,edits=[],[]
    for p in sorted(src.glob("*/*/results.json")):
        obj=json.loads(p.read_text())
        for r in obj["rows"]:
            rows.append(r)
            arm=r["arm"]
            arms[arm].update(correct=r["correct"],exact=r["selected"]==r["target"])
            scenarios[r["scenario"]][arm]+=r["correct"]
            pair[r["domain"],r["sequence"],r["scenario"]][arm]=int(r["correct"])
        for e in obj["edits"]:
            edits.append(dict(domain=p.parent.parent.name,sequence=int(p.parent.name),**e))
            a,b=e["parsed"],e["expected"]
            events.update(legal=a is not None,exact=a==b,invalid=a is None)
            if a:
                events.update(approval_error=a[0]!=b[0],date_error_given_both_approved=a[0] and b[0] and a[1]!=b[1],
                              status_error_given_both_approved=a[0] and b[0] and a[2]!=b[2])
        for kind in ("edit","replay"):
            for f in p.parent.glob(kind+"-*.json"):
                u=json.loads(f.read_text())["usage"]
                costs[kind].update(calls=1,input_tokens=u["prompt_tokens"],output_tokens=u["completion_tokens"])
    assert len(pair)==192 and len(rows)==768 and len(edits)==72 and all(len(v)==4 for v in pair.values())
    for line in (src/"calls.jsonl").read_text().splitlines():
        r=json.loads(line)
        costs["routing"].update(calls=1,input_tokens=r["input_tokens"],output_tokens=r["output_tokens"])
    contrasts={}
    for ref in ("replay","latest","fixed"):
        groups=[[mean(pair[d,s,n]["versioned"]-pair[d,s,n][ref] for n in scenarios) for s in range(80,88)]
                for d in ("ledger","warehouse","support")]
        rng=random.Random(928)
        boots=sorted(mean(v for g in groups for v in rng.choices(g,k=8)) for _ in range(4000))
        contrasts[ref]=[mean(map(mean,groups)),boots[99],boots[3899]]
    dst.mkdir(exist_ok=True,parents=True)
    (dst/"summary.json").write_text(json.dumps(dict(arms=arms,scenarios=scenarios,edits=events,contrasts=contrasts,costs=costs),indent=2)+"\n")
    for name,data in (("queries",rows),("edits",edits)):
        (dst/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in data))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
