"""Score the frozen transfer and retention endpoints."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys

def main(src,dst):
    rows=[r for p in sorted(src.glob("*/*/evaluations.json")) for r in json.loads(p.read_text())]
    assert len(rows)==576
    counts=defaultdict(Counter)
    pair=defaultdict(dict)
    costs=defaultdict(Counter)
    for r in rows:
        c=counts[r["arm"]]
        if r["stage"]<2:
            c["source_"+r["moment"]]+=r["correct"]
            continue
        action,target=r["write"],r["target"]
        c["transfer_correct"]+=r["correct"]
        c["intended_route"]+=r["intended"]
        c["exact_selected"]+=r["selected"]==target
        c["exact_write"]+=action==target
        c["missing_write"]+=action is None
        if action:
            c["wrong_status"]+=action[1]!=target[1]
            c["wrong_operation_or_sign"]+=action[::2]!=target[::2]
        pair[r["domain"],r["sequence"],r["stage"]][r["arm"]]=r["correct"]
    assert len(pair)==48 and all(len(v)==4 for v in pair.values())
    group=[[mean(pair[d,s,i]["scoped"]-pair[d,s,i]["retrieved"] for i in [2,3]) for s in range(80,88)]
           for d in ("ledger","warehouse","support")]
    rng=random.Random(926)
    boot=sorted(mean(v for g in group for v in rng.choices(g,k=8)) for _ in range(4000))
    for name in ["current","retrieved"]:
        for p in src.glob(f"*/*/*/{name}.json"):
            usage=json.loads(p.read_text())["usage"]
            costs[name].update(calls=1,input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"])
    for line in (src/"calls.jsonl").read_text().splitlines():
        r=json.loads(line)
        costs["routing"].update(calls=1,input_tokens=r["input_tokens"],output_tokens=r["output_tokens"])
    dst.mkdir(exist_ok=True,parents=True)
    result=dict(arms=counts,paired=[mean(map(mean,group)),boot[99],boot[3899]],costs=costs)
    (dst/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    (dst/"evaluations.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
