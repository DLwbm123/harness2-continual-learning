from collections import Counter,defaultdict
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
prior=HERE.parent/("phase17" if (HERE.parent/"phase17").is_dir() else "trial17")
spec=importlib.util.spec_from_file_location("scoring",prior/"analyze.py")
scoring=importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)

def read(p):
    return json.loads(p.read_text())

def main(src,dst):
    scoring.main(src,dst,reference="a",intervention="b",primary="final",seed=929)
    summary=read(dst/"summary.json")
    scenarios=defaultdict(Counter)
    rows=[]
    for line in (dst/"sessions.jsonl").read_text().splitlines():
        r=json.loads(line)
        folder=src/r["domain"]/str(r["sequence"])
        case=read(folder/f"case-{r['task']}.json")
        outcome=read(folder/f"{r['task']}-{r['arm']}"/"outcome.json")
        r.update(scenario=case["scenario"],exact_selected=case["target"]==outcome["action"])
        c=summary["arms"][r["arm"]]
        c["exact_selected"]=c.get("exact_selected",0)+r["exact_selected"]
        scenarios[r["scenario"]][r["arm"]]+=r["final"]=="correct"
        rows.append(r)
    costs=defaultdict(Counter)
    edits=[]
    for p in sorted(src.glob("*/*/updates.json")):
        item=read(p)
        for index,(parsed,expected) in enumerate(zip(item["parsed"],item["expected"])):
            edits.append(dict(domain=p.parent.parent.name,sequence=int(p.parent.name),index=index,parsed=parsed,expected=expected))
        for kind in ("edit","replay"):
            for path in p.parent.glob(kind+"-*.json"):
                usage=read(path)["usage"]
                costs[kind].update(calls=1,input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"])
    assert len(edits)==72
    summary.update(scenarios=scenarios,binding_costs=costs,exact_edits=sum(e["parsed"]==e["expected"] for e in edits))
    (dst/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for name,data in (("sessions",rows),("edits",edits)):
        (dst/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in data))

if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
