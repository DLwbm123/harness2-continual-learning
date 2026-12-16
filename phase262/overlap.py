"""Descriptive overlap of successful interventions after all 225 packs are sealed."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import sys


def inspect(root):
    assert (root / "exit1").read_text().strip() == "0"
    assert json.loads((root / "complete.json").read_text())["count"] == 225
    data = defaultdict(dict)
    for path in (root / "packs").glob("*.json"):
        v = json.loads(path.read_text())
        arms = data[v["topic"], v["task"]]
        assert v["arm"] not in arms and len(v["items"]) == 16
        arms[v["arm"]] = v["items"]
    assert len(data) == 15
    result = defaultdict(lambda: defaultdict(Counter))
    for (topic, _), group in sorted(data.items()):
        assert len(group) == 15
        for i in range(16):
            ok = {a: g[i]["ok"] for a, g in group.items()}
            for name, include in [
                ("all", True),
                ("new", ok["Y"] and not ok["F"]),
                ("stable_new", ok["Y"] and not ok["F"] and not ok["A"]),
                ("neither_base", not ok["F"] and not ok["A"]),
            ]:
                if not include:
                    continue
                for target in ("total", topic):
                    d = result[name][target]
                    d["n"] += 1
                    for a in "FACXYNET":
                        d[a] += ok[a]
                    d[f"early_{ok['E']}_late_{ok['T']}"] += 1
                    d["scrambled_" + str(sum(ok["U" + str(j)] for j in range(3)))] += 1
                    d["weighted_" + str(sum(ok["W" + str(j)] for j in range(4)))] += 1
                    d["moved_with_y_only"] += int(
                        group["Y"][i]["move"] and not group["F"][i]["move"]
                    )
                    d["first_bad_before"] += group["F"][i]["first_bad"]
    assert result["all"]["total"]["n"] == 240
    return result


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2, sort_keys=True))
