"""Training-side, prequential test of whether past value predicts the next pseudo-target.

No evaluation inputs, scores, simulator or model are read. The learner can only
use tasks strictly before the one being predicted.
"""

from collections import Counter, defaultdict
from pathlib import Path
import json, sys
import torch
from fit import Rows, fit, marginal
from confirm import orders


def forecast(rows, seq):
    # Each group has a private history. Vocabulary coordinates for a new target
    # are introduced for evaluation only, with zero predicted coefficient.
    old = defaultdict(list)
    value = defaultdict(float)
    scale = defaultdict(float)
    details = {}
    totals = Counter()
    for task in seq:
        stats = Counter()
        observations = [i for i, r in enumerate(rows) if r["task"] == task]
        for token in sorted({rows[i]["neg"] for i in observations}):
            past = old[token]
            new = [i for i in observations if rows[i]["neg"] == token]
            d = Rows([rows[i] for i in past + new], device="cpu")
            active = d.edit[: len(past)]
            xx, yy, qq = d.x[: len(past)], d.y[: len(past)].sign(), d.q[: len(past)]
            x, y, q = d.x[len(past) :], d.y[len(past) :].sign(), d.q[len(past) :]
            credits = torch.tensor(
                [max(-1.0, min(1.0, value[i] / (scale[i] + 0.012))) for i in past],
                dtype=torch.double,
            )
            weights = qq * torch.where(active, 3.0**credits, torch.ones_like(qq))
            existing = {rows[i][k] for i in past for k in ("pos", "neg")}
            seen = [j for j, v in enumerate(d.subset) if v in existing]
            predictions = {}
            for name, w in (("C", qq), ("V", weights)):
                p = torch.zeros_like(y)
                if active.any():
                    p[:, seen] = x @ fit(xx, yy[:, seen], w)
                predictions[name] = p
                stats[name + "_loss"] += float((q[:, None] * (y - p).square()).sum())
            stats["mass"] += float(q.sum())
            stats["points"] += len(new)
            stats["corrections"] += int(d.edit[len(past) :].sum())
            for j, i in enumerate(new):
                r = rows[i]
                if r["pos"] == token:
                    continue
                stats["active_group"] += int(active.any())
                if r["pos"] not in existing:
                    continue
                stats["seen_pair"] += 1
                recovered = {}
                for name, p in predictions.items():
                    support = p[j, d.subset.index(r["pos"])] - p[j, d.subset.index(token)]
                    amount = min(22.0, max(0.0, min(1.5, float(support))) * (r["gap"] + 0.65))
                    recovered[name] = int(amount > r["gap"])
                    stats[name + "_recovered"] += recovered[name]
                diff = recovered["V"] - recovered["C"]
                stats["gained_pairs"] += int(diff > 0)
                stats["lost_pairs"] += int(diff < 0)

            # Only now can this task change credit for future predictions.
            if past:
                new_value, new_scale = marginal(xx, yy, qq, x, y, q)
                for j, i in enumerate(past):
                    if active[j] and value[i] != 0 and float(new_value[j]) != 0:
                        direction = "positive" if value[i] > 0 else "negative"
                        stats[direction + "_history"] += 1
                        stats[direction + "_next_helped"] += int(new_value[j] > 0)
                        stats["direction_matched"] += int(value[i] * float(new_value[j]) > 0)
                    value[i] += float(new_value[j] / q.sum())
                    scale[i] += float(new_scale[j] / q.sum())
            old[token].extend(new)
        details[task] = dict(stats)
        totals.update(stats)
    assert totals["points"] == len(rows)
    assert (
        totals["gained_pairs"] - totals["lost_pairs"]
        == totals["V_recovered"] - totals["C_recovered"]
    )
    assert (
        totals["V_recovered"]
        <= totals["seen_pair"]
        <= totals["active_group"]
        <= totals["corrections"]
    )
    for name in ("C", "V"):
        totals[name + "_mse"] = totals[name + "_loss"] / totals["mass"]
    totals["loss_improvement"] = totals["C_mse"] - totals["V_mse"]
    totals["less_loss"] = sum(r["C_loss"] > r["V_loss"] + 1e-9 for r in details.values())
    totals["more_loss"] = sum(r["C_loss"] + 1e-9 < r["V_loss"] for r in details.values())
    return dict(overall=totals, tasks=details)


def main():
    torch.set_num_threads(1)
    path = Path(sys.argv[1])
    assert (path / "exit1").read_text().strip() == "0"
    rows = torch.load(path / "data.pt", map_location="cpu", weights_only=True)
    tasks = sorted({r["task"] for r in rows})
    assert len(tasks) == 23 and len(rows) == 136
    scores = [forecast(rows, seq) for seq in orders(tasks)]
    (path / "forecast.json").write_text(json.dumps(scores, indent=2) + "\n")
    for result in scores:
        s = Counter(result["overall"])
        print(
            s["points"],
            s["corrections"],
            s["seen_pair"],
            s["C_recovered"],
            s["V_recovered"],
            round(s["loss_improvement"], 5),
            s["less_loss"],
            s["more_loss"],
        )


if __name__ == "__main__":
    main()
