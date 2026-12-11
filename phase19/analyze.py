"""Export delivery results, bank coverage and acquisition costs."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
previous = HERE.parent / ("phase17" if (HERE.parent/"phase17").is_dir() else "trial17")
spec = importlib.util.spec_from_file_location("scoring", previous/"analyze.py")
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def main(src, dst):
    scoring.main(src, dst, reference="original", intervention="verified", primary="final", seed=919)
    summary = dst/"summary.json"
    result = json.loads(summary.read_text())
    acquired = Counter()
    entries = []
    for path in sorted((src/"updates").glob("*/*/*.json")):
        row = json.loads(path.read_text())
        entries.append(dict(domain=path.parent.parent.name, sequence=int(path.parent.name), stage=int(path.stem),
                            action=row["action"], votes=row["votes"]))
        acquired["updates"] += 1
        acquired["confirmed"] += row["action"] is not None
        for usage in row["usage"]:
            acquired.update(calls=1, input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"])
    assert len(entries) == 96
    for path in src.glob("*/*/*/outcome.json"):
        row = json.loads(path.read_text())
        arm = result["arms"][row["arm"]]
        arm["target_available"] = arm.get("target_available", 0) + int(row["target_available"])
        if row["task"] == 0:
            arm["installed_entries"] = arm.get("installed_entries", 0) + row["bank_size"]
    result["acquisition"] = acquired
    summary.write_text(json.dumps(result, indent=2)+"\n")
    (dst/"updates.jsonl").write_text("".join(json.dumps(e)+"\n" for e in entries))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
