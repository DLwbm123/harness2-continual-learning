"""Evaluate frozen monthly snapshots against metadata supplied after model shutdown."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys


def main(src,dst,labels_path):
    labels = {d["id"]:d["effective_on"] for d in json.loads(labels_path.read_text())}
    stats = defaultdict(Counter)
    costs = defaultdict(Counter)
    queries, writes = [], []
    for month in range(1,13):
        folder = src/str(month)
        snapshots = json.loads((folder/"results.json").read_text())
        assert len(snapshots)==8
        seen = []
        previous = {}
        for stage,snap in enumerate(snapshots):
            key = snap["id"]
            seen.append(key)
            for arm,bank in snap["states"].items():
                assert set(bank)==set(seen)
                c = stats[arm]
                c["first_exact"] += bank[key]==labels[key]
                c["first_missing"] += bank[key] is None
                for old in seen[:-1]:
                    current = bank[old]==labels[old]
                    was = previous[arm][old]==labels[old]
                    c["lost"] += was and not current
                    c["recovered"] += not was and current
                if stage==7:
                    c["terminal_exact"] += sum(bank[k]==labels[k] for k in seen)
                    c["terminal_missing"] += sum(v is None for v in bank.values())
            previous = snap["states"]
            writes.append(dict(month=month,stage=stage,id=key,states=previous,target=labels[key],used=snap["used"]))
            for day,counts in snap["counts"].items():
                target = sum(labels[k]<=day for k in seen)
                queries.append(dict(month=month,stage=stage,day=day,counts=counts,target=target))
                for arm,count in counts.items():
                    stats[arm]["correct"] += count==target
        for path in folder.glob("*/*.json"):
            rec = json.loads(path.read_text())
            u = rec["usage"]
            costs[path.stem].update(calls=1,input_tokens=u["prompt_tokens"],output_tokens=u["completion_tokens"],seconds=rec["seconds"])
    assert len(queries)==192 and len({w["id"] for w in writes})==96
    contrasts = {}
    for a,b in (("append","rebuild"),("selected","append"),("selected","guess")):
        groups = [mean(int(r["counts"][a]==r["target"])-int(r["counts"][b]==r["target"])
                       for r in queries if r["month"]==m) for m in range(1,13)]
        rng = random.Random(933)
        boots = sorted(mean(rng.choices(groups,k=12)) for _ in range(4000))
        contrasts[a+"-"+b] = [mean(groups),boots[99],boots[3899]]
    dst.mkdir(exist_ok=True,parents=True)
    summary = dict(arms=stats,paired=contrasts,costs=costs,used=sum(w["used"] for w in writes))
    (dst/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for name,rows in (("queries",queries),("writes",writes)):
        (dst/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
