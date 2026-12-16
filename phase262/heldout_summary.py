"""Read complete packets, keeping repeated orders together in the task bootstrap."""

from collections import Counter
from pathlib import Path
import json, sys
import numpy as np
from analyze import ci


def aggregate(root):
    assert (root / "exit1").read_text().strip() == "0"
    info = json.loads((root / "complete.json").read_text())
    plan = info["planner"]
    arms = "P A MA MR ME MX".split() if plan else "S Sg Sk Sp".split()
    orders = [2] if plan else [0, 1]
    records = {}
    counts = {}
    for p in (root / "packs").glob("*.json"):
        packet = json.loads(p.read_text())
        task, arm, o = packet["task"], packet["arm"], packet["order"]
        key = task, arm, o
        assert key not in records and arm in arms and o in orders
        assert np.isin(packet["ok"], [0, 1]).all()
        records[key] = packet
        assert counts.setdefault(task, len(packet["ok"])) == len(packet["ok"])
    assert len(records) == info["count"] == len(counts) * len(arms) * len(orders)
    assert (len(counts), sum(counts.values())) == ((21, 72) if plan else (23, 86))
    tasks = sorted(counts)
    rates, metrics, vals = {}, {}, {}
    for a in arms:
        packs = [records[t, a, i] for t in tasks for i in orders]
        costs = Counter()
        edits = Counter()
        for packet in packs:
            costs.update(packet["cost"])
            edits.update(packet["patch"])
        values = [np.array([records[t, a, i]["ok"] for i in orders]) for t in tasks]
        per = np.array([v.mean(1) for v in values]) * 100
        total = np.concatenate(values, axis=1)
        vals[a] = values
        rates[a] = per
        metrics[a] = dict(
            macro=round(per.mean(), 4),
            by_order=per.mean(0).round(4).tolist(),
            n=int(total.size),
            correct=int(total.sum()),
            pct=round(total.mean() * 100, 4),
            coverage=(per > 0).sum(0).tolist(),
            mean_tokens=round(costs["decoded"] / total.size, 3),
            cost=costs,
            patch=edits,
        )
    assert sum(m["cost"]["calls"] for m in metrics.values()) == info["stats"]["calls"]
    compare = (
        # Additional comparisons to A and between the two tied arms are descriptive.
        "ME-P ME-A ME-MA ME-MR MX-P MX-ME MR-P MA-P A-P MR-A MA-A MX-A MA-MX"
        if plan
        else "Sp-Sg Sp-S Sp-Sk Sk-Sg Sk-S Sg-S"
    )
    pairs = {}
    for desc in compare.split():
        a, b = desc.split("-")
        x = rates[a] - rates[b]
        d = np.concatenate([v - u for v, u in zip(vals[a], vals[b], strict=True)], axis=1)
        pairs[desc] = dict(
            macro_ci=ci(x.mean(1)),
            by_order=x.mean(0).round(4).tolist(),
            wins=int((d > 0).sum()),
            losses=int((d < 0).sum()),
            better=int((x.mean(1) > 0).sum()),
            worse=int((x.mean(1) < 0).sum()),
        )
    per_task = {
        t: dict(n=counts[t], correct={a: vals[a][j].sum(1).tolist() for a in arms})
        for j, t in enumerate(tasks)
    }
    out = dict(metrics=metrics, pairs=pairs, by_task=per_task)
    if plan:
        delta = np.concatenate([a - b for a, b in zip(vals["ME"], vals["P"], strict=True)], axis=1)
        stable = np.concatenate([a == b for a, b in zip(vals["A"], vals["P"], strict=True)], axis=1)
        out["stable"] = dict(
            n=int(stable.sum()),
            wins=int((delta[stable] > 0).sum()),
            losses=int((delta[stable] < 0).sum()),
        )
    return out


if __name__ == "__main__":
    print(json.dumps(aggregate(Path(sys.argv[1])), indent=2))
