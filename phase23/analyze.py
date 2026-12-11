"""Score final delivery and count observed writes to similarly named files."""
from collections import Counter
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
    scoring.main(src,dst,reference="ordinary",intervention="bound",primary="final",seed=923)
    counts = Counter(ordinary=0,bound=0)
    for path in src.glob("*/*/*/outcome.json"):
        arm = json.loads(path.read_text())["arm"]
        for line in (path.parent/"events.jsonl").read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            part = event.get("part",{})
            state = part.get("state",{})
            if event.get("type") != "tool_use" or part.get("tool") not in ("write","edit","apply_patch","multiedit") or state.get("status") != "completed":
                continue
            target = Path(state.get("input",{}).get("filePath",""))
            if target.name in ("compute.py","core.py","policy.json") and target.parent.name != "scripts":
                counts[arm] += 1
                break
    path = dst/"summary.json"
    result = json.loads(path.read_text())
    result["other_location_write_sessions"] = counts
    path.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
