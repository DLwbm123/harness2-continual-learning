"""Export paired final delivery and differences in executed historical actions."""
import importlib.util
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
prior = HERE.parent/("phase17" if (HERE.parent/"phase17").is_dir() else "trial17")
spec = importlib.util.spec_from_file_location("scoring", prior/"analyze.py")
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)


def main(src,dst):
    scoring.main(src,dst,reference="whole",intervention="fields",primary="final",seed=921)
    pairs = defaultdict(dict)
    for path in src.glob("*/*/*/outcome.json"):
        r = json.loads(path.read_text())
        pairs[r["domain"],r["sequence"],r["task"]][r["arm"]] = r
    counts = Counter()
    for pair in pairs.values():
        w,f = pair["whole"],pair["fields"]
        assert w["selected"] == f["selected"] and w["bank_size"] == f["bank_size"]
        counts["changed_action"] += w["action"] != f["action"]
        counts["wrong_to_correct"] += w["installed"] != w["expected"] and f["installed"] == f["expected"]
        counts["correct_to_wrong"] += w["installed"] == w["expected"] and f["installed"] != f["expected"]
    path = dst/"summary.json"
    result = json.loads(path.read_text())
    result["program_changes"] = counts
    path.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
