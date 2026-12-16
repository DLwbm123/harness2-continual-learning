"""Score the sealed matched interventions. The statistical unit is the task type."""

from collections import Counter
from pathlib import Path
import json, os, sys
import numpy as np

from analyze import ci

END = "F A C S Sg Su R Rg Ru D Dg Du".split()
NOW = "C S Sg Su R D".split()


def read(root, instant):
    assert (root / "exit1").read_text().strip() == "0"
    meta = json.loads((root / "complete.json").read_text())
    assert meta["moment"] == ("immediate" if instant else "final")
    seq = meta["sequences"]
    assert len(seq) == 2 and seq[0] == seq[1][::-1] and len(set(seq[0])) == 23
    data, topic = {}, {}
    for file in sorted((root / "packs").glob("*.json")):
        p = json.loads(file.read_text())
        key = p["task"], p["arm"], p["order"]
        assert key not in data and len(p["items"]) == 16
        assert p["topic"] == topic.setdefault(p["task"], p["topic"])
        data[key] = p
    tasks = sorted(topic)
    assert len(tasks) == 15 and set(tasks) <= set(seq[0])
    arms = NOW if instant else END
    out = {}
    for a in arms:
        indices = [2] if not instant and a in ("F", "A", "C") else [0, 1]
        packs = [[data[k, a, i] for k in tasks] for i in indices]
        out[a] = {
            m: np.asarray([[[r[m] for r in p["items"]] for p in order] for order in packs])
            for m in ("ok", "steps", "raw", "first_bad", "move")
        }
        assert np.isin(out[a]["ok"], [0, 1]).all()
        for attr in ("patch", "cost"):
            out[a][attr] = sum((Counter(p[attr]) for group in packs for p in group), Counter())
    assert len(data) == meta["count"] == (180 if instant else 315)
    return tasks, topic, seq, out, meta


def percent(x):
    return round(float(np.mean(x) * 100), 4)


def rate(d, topic, tasks):
    a = d["ok"]
    cost = d["cost"]
    changes = d["patch"]
    per_topic = {
        t: percent(a[:, [topic[k] == t for k in tasks]]) for t in sorted(set(topic.values()))
    }
    return dict(
        pct=percent(a),
        correct=int(a.sum()),
        n=int(a.size),
        per_order=[percent(g) for g in a],
        by_topic=per_topic,
        topic_mean=round(float(np.mean(list(per_topic.values()))), 4),
        first_bad=percent(d["first_bad"]),
        moved_first=percent(d["move"]),
        steps=round(float(d["steps"].mean()), 4),
        raw=round(float(d["raw"].mean()), 4),
        decoded=round(cost["decoded"] / a.size, 4),
        patch=changes,
        cost=cost,
    )


def paired(a, b):
    d = a - b
    per_task = d.mean((0, 2))
    return dict(
        macro_ci=ci(per_task * 100),
        n=int(d.size),
        per_order=[percent(g) for g in d],
        wins=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        more_tasks=int((per_task > 0).sum()),
        less_tasks=int((per_task < 0).sum()),
    )


def common(z, x, h):
    """Allocate successes by whether either single component already succeeded."""
    return {
        f"{u}{v}": dict(count=int(mask.sum()), success=int(z[mask].sum()))
        for u in [0, 1]
        for v in [0, 1]
        for mask in [(x == u) & (h == v)]
    }


def retention(a, b, f, keep):
    before = a + np.zeros_like(keep[:, :, None], dtype=int)
    end = b + np.zeros_like(before)
    base = f + np.zeros_like(before)

    def macro(arr):
        return (arr.mean(axis=2) * keep).sum(0) / keep.sum(0)

    dif = before - end
    return dict(
        before=percent(macro(before)),
        end=percent(macro(end)),
        base=percent(macro(base)),
        learned_ci=ci(100 * macro(before - base)),
        drop_ci=ci(100 * macro(dif)),
        n=int(dif[keep].size),
        per_order=[percent(g[select]) for g, select in zip(dif, keep, strict=True)],
        lost=int((dif[keep] > 0).sum()),
        gained=int((dif[keep] < 0).sum()),
        last_task_count=int(dif[~keep].size),
        last_task_flips=int((dif[~keep] != 0).sum()),
    )


def aggregate(final, immediate=None):
    tasks, topic, seq, d, meta = read(final, False)
    get = lambda a: d[a]["ok"]
    pairs = "A-F C-F S-F R-F D-F D-R D-S R-S C-S C-R C-D Su-R Su-D Su-Ru Su-Du Du-Ru".split()
    for a in "SRD":
        pairs += [a + "u-" + a, a + "u-" + a + "g", a + "u-C", a + "g-" + a, a + "g-C", a + "u-F"]
    out = dict(
        tasks=tasks,
        topics=topic,
        orders=seq,
        probes=meta["probes"],
        metrics={a: rate(d[a], topic, tasks) for a in END},
        pairs={k: paired(*[get(v) for v in k.split("-")]) for k in pairs},
        joint={a + s: common(get(a + s), get(a), get("C")) for a in "SRD" for s in "gu"},
        counts={k: {a: get(a)[:, j].sum(1).tolist() for a in END} for j, k in enumerate(tasks)},
    )
    if immediate is not None:
        tasks2, topics2, seq2, q, meta2 = read(immediate, True)
        assert (tasks, topic, seq) == (tasks2, topics2, seq2)
        keep = np.asarray([[k != s[-1] for k in tasks] for s in seq])
        assert keep.any(axis=0).all()
        out["now"] = {a: rate(q[a], topic, tasks) for a in NOW}
        out["now_probes"] = meta2["probes"]
        out["forget"] = {a: retention(q[a]["ok"], get(a), get("F"), keep) for a in NOW}
        out["now_counts"] = {
            k: {a: q[a]["ok"][:, j].sum(1).tolist() for a in NOW} for j, k in enumerate(tasks)
        }
        out["extra_drop"] = {
            a + "-" + b: retention(
                q[a]["ok"] - q[b]["ok"], get(a) - get(b), np.zeros_like(get("F")), keep
            )["drop_ci"]
            for a, b in [("Su", "S"), ("Su", "Sg"), ("Su", "C"), ("D", "R")]
        }
    return out


if __name__ == "__main__":
    os.umask(0o077)
    dirs = list(map(Path, sys.argv[1:]))
    assert 1 <= len(dirs) <= 2
    result = aggregate(*dirs)
    (dirs[-1] / "aggregate.json").write_text(json.dumps(result, indent=2) + "\n")
    print("end", len(result["metrics"]), "retest", len(result.get("now", {})))
