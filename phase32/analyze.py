"""Score the completed streams using the withheld API effective_on field."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys

def main(src,dst,labels_path):
    labels={d["id"]:d["effective_on"] for d in json.loads(labels_path.read_text())}
    manifest={d["id"]:d for d in json.loads(Path(__file__).with_name("manifest.json").read_text())}
    stats=defaultdict(Counter)
    costs=defaultdict(Counter)
    docs,rows=[],[]
    for month in range(1,13):
        folder=src/str(month)
        obj=json.loads((folder/"results.json").read_text())
        for entry in obj["bank"]:
            gold=labels[entry["id"]]
            docs.append(dict(**entry,month=month,target=gold,multiple=manifest[entry["id"]]["multiple"]))
            for arm,v in entry["values"].items():
                c=stats[arm]
                c["write_exact"]+=v==gold
                c["missing"]+=v is None
                c["wrong_publication"]+=v==entry["published"] and v!=gold
                c["multi_exact" if manifest[entry["id"]]["multiple"] else "other_exact"]+=v==gold
        for r in obj["rows"]:
            gold=sum(labels[d["id"]]<=r["day"] for d in obj["bank"][:r["stage"]+1])
            rows.append(dict(**r,target=gold))
            for arm,v in r["counts"].items():
                stats[arm]["correct"]+=v==gold
                stats[arm][f"horizon_{r['horizon']}"]+=v==gold
        for name in ("direct","mentions"):
            for p in folder.glob(f"*/{name}.json"):
                u=json.loads(p.read_text())["usage"]
                costs[name].update(calls=1,input_tokens=u["prompt_tokens"],output_tokens=u["completion_tokens"])
    assert len(docs)==96 and len(rows)==192
    deltas={}
    for ref in ("direct","guess"):
        groups=[mean(int(r["counts"]["selected"]==r["target"])-int(r["counts"][ref]==r["target"])
                     for r in rows if r["month"]==m) for m in range(1,13)]
        rng=random.Random(932)
        boot=sorted(mean(rng.choices(groups,k=12)) for _ in range(4000))
        deltas[ref]=[mean(groups),boot[99],boot[3899]]
    result=dict(arms=stats,paired=deltas,costs=costs,selected_mentions=sum(d["used"] for d in docs))
    dst.mkdir(exist_ok=True,parents=True)
    (dst/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    for name,data in (("writes",docs),("queries",rows)):
        (dst/f"{name}.jsonl").write_text("".join(json.dumps(d)+"\n" for d in data))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
