"""Publish final deliveries, historical acquisition outcomes and model costs."""
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
prior = HERE.parent/("phase17" if (HERE.parent/"phase17").is_dir() else "trial17")
spec = importlib.util.spec_from_file_location("scoring",prior/"analyze.py")
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def main(src,dst):
    scoring.main(src,dst,reference="joint",intervention="verified",primary="final",seed=924)
    tasks = json.loads((HERE/"tasks.json").read_text())
    updates = []
    order = {}
    costs = defaultdict(Counter)
    for path in sorted((src/"learning").glob("*/*/*/installed.json")):
        domain,seq,stage = path.relative_to(src/"learning").parts[:3]
        r = json.loads(path.read_text())
        order[domain,int(seq),r["task"]] = int(stage)
        votes = json.loads((path.parent/"votes.json").read_text())
        proposal = json.loads((path.parent/"proposal.json").read_text())
        for name,uses in (("shared_joint",[proposal["usage"]]),("extra_verification",votes["usage"])):
            for usage in uses:
                costs[name].update(calls=1,input_tokens=usage["prompt_tokens"],output_tokens=usage["completion_tokens"])
        updates.append(dict(domain=domain,sequence=int(seq),stage=int(stage),task=r["task"],
                            target=tasks[domain][r["task"]]["action"],joint=r["joint"],verified=r["verified"],votes=votes["votes"]))
    assert len(updates) == len(order) == 96
    path = dst/"summary.json"
    summary = json.loads(path.read_text())
    for arm, counts in summary["arms"].items():
        counts["exact_updates"] = sum(u[arm] == u["target"] for u in updates)
        counts["installed_updates"] = sum(u[arm] is not None for u in updates)
    for outcome in src.glob("*/*/*/outcome.json"):
        r = json.loads(outcome.read_text())
        c = summary["arms"][r["arm"]]
        c["target_available"] = c.get("target_available",0)+r["target_available"]
    for l in (dst/"sessions.jsonl").read_text().splitlines():
        r = json.loads(l)
        if order[r["domain"],r["sequence"],r["task"]] < 4:
            c = summary["arms"][r["arm"]]
            c["older_final_correct"] = c.get("older_final_correct",0)+(r["final"]=="correct")
    summary["learning_costs"] = costs
    path.write_text(json.dumps(summary,indent=2)+"\n")
    (dst/"updates.jsonl").write_text("".join(json.dumps(u)+"\n" for u in updates))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
