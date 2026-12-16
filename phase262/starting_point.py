"""Describe coverage of a fixed planner on new scenes using a prior panel for grouping."""

import json
from pathlib import Path


def coverage(panel, planning):
    prior = panel["by_task"]
    now = planning["counts"]
    assert set(prior) == set(now) and len(now) == 23
    observed = {t for t, g in prior.items() if sum(g["correct"]["P"])}
    assert len(observed) == 8

    def summarize(keys):
        n = len(keys)
        arms = {}
        for name, result in planning["metrics"].items():
            rows = [now[t][name] for t in sorted(keys)]
            totals = [sum(v) for v in zip(*rows, strict=True)]
            assert len(totals) == len(result["per_order"])
            wins = [sum(row) / len(row) for row in rows]
            assert all(0 <= u <= 4 for row in rows for u in row)
            arms[name] = dict(
                rate=round(25 * sum(wins) / n, 4),
                any_success=sum(v > 0 for v in wins),
                success_per_order=totals,
                by_order_coverage=[sum(x > 0 for x in v) for v in zip(*rows, strict=True)],
            )
        return dict(types=n, cases=4 * n, arms=arms)

    out = dict(
        all=summarize(now),
        prior_success=summarize(observed),
        no_prior_success=summarize(set(now) - observed),
    )
    for a, result in planning["metrics"].items():
        assert abs(out["all"]["arms"][a]["rate"] - result["pct"]) < 0.0001
        assert sum(out["all"]["arms"][a]["success_per_order"]) == result["correct"]
    return out


if __name__ == "__main__":
    src = Path(__file__).parent / "recorded"
    args = [json.loads((src / f"{s}.json").read_text()) for s in ["panel", "planning"]]
    print(json.dumps(coverage(*args), indent=2))
