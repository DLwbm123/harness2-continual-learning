"""Paired four-condition analysis with the preceding models and paper as references."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "phase303"
PRIOR = HERE.parent / "phase304"
sys.path.insert(0, str(OLD))
from report import ARMS, FLASH, DENSE, build_report


def ratio(n, d):
    return 100*n/d if d else None


def summarize(data):
    assert data["checked"] == dict(acquisition=1584, test=2700, reports=540)
    assert data["resources"]["device"] == 4
    prev = json.loads((OLD / "recorded/summary.json").read_text())
    assert data["families"] == prev["families"]
    small = json.loads((OLD / "recorded/comparison.json").read_text())["overall"]
    isolated = json.loads((PRIOR / "recorded/summary.json").read_text())["tests"]["overall"]["new"]
    assert isolated["n"] == 135 and isolated["wins"] == 45
    results = build_report(data)
    comparisons = {}
    for i, name in enumerate(ARMS):
        row = results["overall"][name]
        start, end = row["checkpoints"][0], row["checkpoints"][-1]
        assert start["attempts"] == end["attempts"] == 135
        ref = small[name]
        stats = results["diagnostics"][name]["training"]
        comparisons[name] = {
            "initial_vs_single_32b_pp": start["fsr"] - isolated["fsr"],
            "final_vs_30b_pp": end["fsr"] - ref["checkpoints"][-1]["fsr"],
            "gain_vs_30b_pp": row["gain"]["fsr_pp"] - ref["gain"]["fsr_pp"],
            "final_advantage_change_vs_30b_pp": row["vs_base"]["fsr_pp"] - ref["vs_base"]["fsr_pp"],
            "paper_flash_final": FLASH["final"][i],
            "paper_flash_gain": FLASH["gain"][i],
            "paper_dense_gain": DENSE["gain"][i],
        }
        if name in ("ace", "reasoningbank"):
            tp = stats.get("self_positive_and_solved", 0)
            fp = stats.get("positive_self_assessment", 0) - tp
            fn = stats.get("solved", 0) - tp
            tn = stats["episodes"] - tp - fp - fn
            assert min(tp, fp, fn, tn) >= 0
            comparisons[name]["self_assessment"] = dict(
                tp=tp, fp=fp, tn=tn, fn=fn, accuracy=ratio(tp+tn, stats["episodes"]),
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn))
    results["reference_comparisons"] = comparisons
    return results


if __name__ == "__main__":
    folder = HERE / "recorded"
    numbers = summarize(json.loads((folder / "summary.json").read_text()))
    (folder / "comparison.json").write_text(json.dumps(numbers, indent=2, allow_nan=False)+"\n")
    for name, row in numbers["overall"].items():
        print(name, *(round(v, 2) for v in [row["checkpoints"][0]["fsr"],
              row["checkpoints"][-1]["fsr"], row["gain"]["fsr_pp"],
              row["vs_base"]["fsr_pp"], row["net_gain_pp"]]))
