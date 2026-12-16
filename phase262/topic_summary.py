"""Compare outcomes only after the complete panel has been sealed."""

from collections import Counter, defaultdict
from pathlib import Path
import sys, os, json
import numpy as np
from analyze import ci


def analyze(root):
    assert (root / "exit1").read_text().strip() == "0"
    run = json.loads((root / "complete.json").read_text())
    files = list((root / "packs").glob("*.json"))
    assert len(files) == run["count"] == 225
    data = defaultdict(dict)
    topic = {}
    cost = defaultdict(Counter)
    for f in files:
        v = json.loads(f.read_text())
        k = v["task"]
        a = v["arm"]
        topic[k] = v["topic"]
        assert a not in data[k] and len(v["items"]) == 16
        data[k][a] = v["items"]
        cost[a[0]].update(v["cost"])
    tasks = sorted(data)
    assert len(tasks) == 15 and all(len(g) == 15 for g in data.values())
    topics = sorted(set(topic.values()))
    groups = {t: np.array([topic[k] == t for k in tasks]) for t in topics}
    assert len(topics) == 5

    def get(arm, metric="ok"):
        variants = (
            [arm + str(j) for j in range(3 if arm == "U" else 4)] if arm in ("U", "W") else [arm]
        )
        return np.array([[[s[metric] for s in data[k][a]] for k in tasks] for a in variants])

    def report(arm):
        result = {}
        a = get(arm)
        avg = a.mean((0, 2))
        result.update(
            pct=round(float(a.mean() * 100), 4),
            correct=int(a.sum()),
            n=int(a.size),
            topic_avg=round(
                float(np.mean([avg[mask].mean() for mask in groups.values()]) * 100), 4
            ),
            per_topic={t: round(float(avg[mask].mean() * 100), 4) for t, mask in groups.items()},
            per_variant=(a.mean((1, 2)) * 100).round(4).tolist(),
        )
        for key in ["by3", "by6", "by12", "steps", "first_bad", "move", "raw"]:
            result[key] = round(
                float(get(arm, key).mean() * (1 if key in ("steps", "raw") else 100)), 5
            )
        result["decoded"] = round(cost[arm]["decoded"] / a.size, 4)
        return result

    def delta(x, y):
        a = get(x) - get(y)
        d = a.mean((0, 2))
        marginal = {t: round(float(d[mask].mean() * 100), 4) for t, mask in groups.items()}
        return dict(
            macro_ci=ci(100 * d),
            by_topic=marginal,
            topic_mean_ci=ci(list(marginal.values())),
            improved=int((a > 0).sum()),
            lost=int((a < 0).sum()),
            n=int(a.size),
            more=int((d > 1e-8).sum()),
            less=int((d < -1e-8).sum()),
        )

    metrics = {a: report(a) for a in "FACXYNETUW"}
    comparisons = {
        k: delta(*k.split("-"))
        for k in "Y-F Y-A Y-X Y-N Y-U C-F X-F W-Y W-N E-F T-F Y-E Y-T A-F".split()
    }
    before = {
        k: dict(topic=topic[k], correct={t: sum(r["ok"] for r in trial) for t, trial in g.items()})
        for k, g in data.items()
    }
    return dict(
        metrics=metrics, pairs=comparisons, by_task=before, source=run["detail"], costs=cost
    )


if __name__ == "__main__":
    os.umask(0o077)
    root = Path(sys.argv[1])
    obj = analyze(root)
    (root / "aggregate.json").write_text(json.dumps(obj, indent=2) + "\n")
    print("summary", len(obj["metrics"]))
