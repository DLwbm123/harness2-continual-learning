"""Re-score development only, retaining anonymous counts and matched outcomes."""
from pathlib import Path
import json
import score


def collect():
    items, meta = score.readsplit("development")
    groups = dict(zip(("missing", "complete"), meta["aliases"]["pilot"], strict=True))
    keys = [key for ids in groups.values() for key in ids]
    assert len(set(keys)) == len(keys) == 16
    out = {}
    for run, name in (("245", "list"), ("246", "native")):
        folder = score.R / run
        assert (folder / "exit1").read_text().strip() == "0"
        end = json.loads((folder / "complete.json").read_text())
        section = {"gate_disagree_and_total": end["native"], "usage": end["stats"]}
        for policy in ("basic", "decision"):
            rows = json.loads((folder / (policy + ".json")).read_text())
            assert sorted(row["key"] for row in rows) == sorted(keys)
            grades = {row["key"]: score.grade(items, row) for row in rows}
            section[policy] = {"overall": score.summary(list(grades.values()))}
            for group, ids in groups.items():
                vals = [grades[key] for key in ids]
                section[policy][group] = {
                    "counts": score.summary(vals),
                    "success": [g["ok"] for g in vals],
                    "strict_success": [g["strict"] for g in vals],
                }
        out[name] = section
    return out


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2))
