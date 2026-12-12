from collections import Counter,defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys


def main(src,dst):
    rows,updates=[],[]
    stats=defaultdict(Counter)
    edits=defaultdict(Counter)
    costs=defaultdict(Counter)
    pairs=defaultdict(dict)
    for p in sorted(src.glob("*/*/results.json")):
        obj=json.loads(p.read_text())
        for r in obj["rows"]:
            rows.append(r)
            c=stats[r["arm"]]
            c[r["kind"]+"_correct"]+=r["correct"]
            if r["kind"]!="other":
                c["primary_correct"]+=r["correct"]
                c["primary_exact"]+=r["exact"]
                pairs[r["domain"],r["sequence"],r["query"]][r["arm"]]=int(r["correct"])
        for u in obj["updates"]:
            updates.append(u)
            c=edits[u["arm"]]
            before,after=u["original"]==u["expected"],u["chosen"]==u["expected"]
            c.update(exact=after,triggered=u["triggered"],accepted=u["accepted"])
            c[u["kind"]+"_repaired"]+=not before and after
            c[u["kind"]+"_damaged"]+=before and not after
            c[u["kind"]+"_errors"]+=not after
            c["wrong_first_no_trigger"]+=not before and not u["triggered"]
            if u["triggered"]:
                usage=json.loads((p.parent/f"review-{u['index']}.json").read_text())["usage"]
                costs["logical_"+u["arm"]].update(calls=1,input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"])
        for name in ("edit","review"):
            for f in p.parent.glob(name+"-*.json"):
                usage=json.loads(f.read_text())["usage"]
                costs[name].update(calls=1,input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"])
    assert len(rows)==648 and len(updates)==288 and len(pairs)==192
    deltas={}
    for ref in ("original","reread"):
        groups=[[mean(pairs[d,s,i]["evidence"]-pairs[d,s,i][ref] for i in range(8)) for s in range(80,88)]
                for d in ("ledger","warehouse","support")]
        rng=random.Random(930)
        boots=sorted(mean(x for g in groups for x in rng.choices(g,k=8)) for _ in range(4000))
        deltas[ref]=[mean(map(mean,groups)),boots[99],boots[3899]]
    for line in (src/"calls.jsonl").read_text().splitlines():
        r=json.loads(line)
        costs["routing"].update(calls=1,input_tokens=r["input_tokens"],output_tokens=r["output_tokens"])
    dst.mkdir(exist_ok=True,parents=True)
    (dst/"summary.json").write_text(json.dumps(dict(arms=stats,edits=edits,paired=deltas,costs=costs),indent=2)+"\n")
    for name,data in (("queries",rows),("edits",updates)):
        (dst/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in data))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
