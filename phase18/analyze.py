"""Score the frozen final-delivery contrast and report action changes and routing cost."""
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
previous = HERE.parent / ("phase17" if (HERE.parent / "phase17").exists() else "trial17")
spec = importlib.util.spec_from_file_location("scoring", previous / "analyze.py")
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def main(src, dst):
    scoring.main(src, dst, reference="examples", intervention="described", primary="final", seed=918)
    summary = dst / "summary.json"
    result = json.loads(summary.read_text())
    pairs = defaultdict(dict)
    for path in src.glob("*/*/*/outcome.json"):
        row = json.loads(path.read_text())
        key = (row["domain"], row["sequence"], row["task"])
        pairs[key][row["arm"]] = row
    changes = Counter()
    for pair in pairs.values():
        a, b = pair["examples"], pair["described"]
        changes["selected_index"] += a["selected"] != b["selected"]
        changes["executed_action"] += a["action"] != b["action"]
        changes["wrong_to_correct"] += a["installed"] != a["expected"] and b["installed"] == b["expected"]
        changes["correct_to_wrong"] += a["installed"] == a["expected"] and b["installed"] != b["expected"]
    costs = defaultdict(Counter)
    for line in (src / "calls.jsonl").read_text().splitlines():
        call = json.loads(line)
        arm = "described" if "Executable behavior:" in call["prompt"] else "examples"
        costs[arm].update(calls=1, input_tokens=call["input_tokens"], output_tokens=call["output_tokens"])
    result.update(action_changes=changes, routing_costs=costs)
    summary.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
