"""Relate paired outcome changes to replicated controls; no raw decisions are exported."""

from pathlib import Path
import json, sys
from collections import Counter


def compare(raw):
    d = raw["data"]
    exemplar = next(iter(d.values()))
    names = [k[:-1] for k in exemplar if k.endswith("e0")]
    sim = "end" in exemplar["F"][0]
    report = {}
    for method in names:
        res = []
        for order in (0, 1):
            tally = Counter()
            for task, arms in d.items():
                by = arms[method + str(order)]
                for j, row in enumerate(by):
                    f, a = arms["F"][j], arms["A"][j]
                    b, c, t = f["success"], a["success"], row["success"]
                    tally.update(
                        n=1,
                        base_unstable=int(b != c),
                        flips_vs_F=int(t != b),
                        flips_vs_A=int(t != c),
                        unstable_gain=int(t > b and c > b),
                        unstable_loss=int(t < b and c < b),
                        stable_gain=int(t > b and c == b),
                        stable_loss=int(t < b and c == b),
                        stable_outcome=int(t == b == c),
                        changed_output=int(row["different"]),
                    )
                    if sim:
                        tally["base_score_unstable"] += int(f["end"] != a["end"])
                    if "P" in arms:
                        p = arms["P"][j]["success"]
                        tally.update(
                            plan_gain=int(p > b),
                            captured_plan_gain=int(p > b and t > b),
                            captured_plan_stable=int(p > b and t > b and c == b),
                        )
            assert (
                tally["stable_gain"]
                + tally["stable_loss"]
                + tally["unstable_gain"]
                + tally["unstable_loss"]
                == tally["flips_vs_F"]
            )
            res.append(tally)
        report[method] = res
    return report


if __name__ == "__main__":
    raw = json.loads(Path(sys.argv[1]).read_text())
    Path(sys.argv[2]).write_text(json.dumps(compare(raw), indent=2) + "\n")
