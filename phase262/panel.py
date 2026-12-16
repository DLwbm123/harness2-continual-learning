"""Paired task bootstrap for unbalanced numbers of fresh variations per task."""

from pathlib import Path
import numpy as np, json, sys
from analyze import ci


def panel(terminal, curve=None):
    data = {k: dict(v) for k, v in terminal["data"].items()}
    order = terminal["orders"]
    if curve:
        assert order == curve["orders"]
        for k, arms in curve["data"].items():
            assert not set(arms) & set(data[k])
            data[k].update(arms)
    tasks = sorted(data)
    for k in tasks:
        ids = [u["i"] for u in data[k]["F"]]
        assert all([r["i"] for r in arm] == ids for arm in data[k].values())
    m = len(order)
    n = len(tasks)
    assert n == 23 and m == 4 and all(order[i][::-1] == order[i + 1] for i in [0, 2])
    # V0 as an arm means pre-learning, while key V0 means terminal order zero.
    # Only these explicitly shared policies can be read without an order suffix.
    fixed = lambda a: a in {"F", "A", "B", "N", "C", "J", "X", "Z", "H", "P", "J1"}
    for k in tasks:
        for a in ["V", "L", "C0", "C1", "C2", "V0", "V1", "V2"] if curve else ["V", "L"]:
            assert all(a + str(o) in data[k] for o in range(m))

    def arr(k, a, name="ok"):
        return np.asarray(
            [[e[name] for e in data[k][a if fixed(a) else a + str(o)]] for o in range(m)]
        )

    def cell(a, name="ok"):
        return np.stack([arr(k, a, name).mean(axis=1) for k in tasks], axis=1)

    def compare(a, b):
        diffs = [arr(k, a) - arr(k, b) for k in tasks]
        score = np.stack([d.mean(axis=1) for d in diffs], axis=1) * 100
        total = np.concatenate(diffs, axis=1)
        if fixed(a) and fixed(b):
            total = total[:1]
        return dict(
            macro_ci=ci(score.mean(0)),
            by_order=score.mean(1).round(5).tolist(),
            micro=round(float(total.mean() * 100), 5),
            gains=int((total > 0).sum()),
            losses=int((total < 0).sum()),
            more_tasks=int((score.mean(0) > 1e-10).sum()),
            fewer_tasks=int((score.mean(0) < -1e-10).sum()),
        )

    names = ["F", "A", "B", "N", "C", "V", "L", "J", "X", "Z", "H", "P"]
    pairs = "C-F C-A C-J C-N C-B N-F X-F X-Z X-A C-X V-C V-J V-F V-A V-L V-P C-P P-F H-F A-F V-H C-H".split()
    if curve:
        names += ["J1", "C0", "C1", "C2", "V0", "V1", "V2"]
        pairs += "V1-J1 C1-J1 V2-J C2-J V2-C2 V1-C1 V0-F C0-F J1-F J-F".split()
    result = dict(
        n=n,
        items=182,
        orders=order,
        metrics={},
        by_task={},
        pairs={},
        costs={**terminal["costs"], **(curve["costs"] if curve else {})},
    )
    for a in names:
        d = cell(a)
        full = np.concatenate([arr(k, a) for k in tasks], axis=1)
        if fixed(a):
            full = full[:1]
        result["metrics"][a] = dict(
            macro=round(float(d.mean() * 100), 5),
            micro=round(float(full.mean() * 100), 5),
            correct=int(full.sum()),
            cases=int(full.size),
            per_order=(100 * d.mean(1)).round(5).tolist(),
            raw=round(float(cell(a, "raw").mean()), 5),
            steps=round(float(cell(a, "steps").mean()), 4),
            early=round(float(cell(a, "early").mean() * 100), 4),
            moved=round(float(cell(a, "move").mean() * 100), 4),
            focus=round(float(cell(a, "focus").mean() * 100), 4),
        )
    for pair in pairs:
        result["pairs"][pair] = compare(*pair.split("-"))
    for k in tasks:
        result["by_task"][k] = dict(
            n=len(data[k]["F"]),
            correct={a: arr(k, a).sum(1).tolist()[: 1 if fixed(a) else m] for a in names},
        )
    result["follow"] = max(result["metrics"][a]["macro"] for a in ("C", "V")) > max(
        result["metrics"][a]["macro"] for a in ("F", "A")
    )
    if curve:
        pos = np.array([[seq.index(k) for k in tasks] for seq in order])

        def late(d):
            # The same task is contrasted in each pair of reversed streams.
            comp = []
            for j in (0, 2):
                comp.append((d[j] - d[j + 1]) * np.sign(pos[j] - pos[j + 1]))
            eligible = np.stack([pos[0] != pos[1], pos[2] != pos[3]])
            return weighted(np.stack(comp), eligible)

        def weighted(d, eligible):
            idx = np.random.default_rng(262).integers(n, size=(10000, n))
            num = (eligible * d).sum(0)
            den = eligible.sum(0)
            sample = num[idx].sum(1) / den[idx].sum(1)
            return [
                round(100 * float(x), 5)
                for x in (num.sum() / den.sum(), *np.percentile(sample, [2.5, 97.5]))
            ]

        result["curve"] = {}
        for k in "CV":
            early, mid, after, final = [cell(k + s) for s in ["0", "1", "2", ""]]
            elig = pos < n - 1
            half = (mid - early) - (cell("J1") - cell("F"))
            last = (after - early) - (cell("J") - cell("F"))
            transitions = np.concatenate(
                [(arr(t, k + "2") - arr(t, k))[elig[:, j]].ravel() for j, t in enumerate(tasks)]
            )
            result["curve"][k] = dict(
                immediate=round(float(100 * after[elig].mean()), 5),
                final=round(float(100 * final[elig].mean()), 5),
                forgetting=weighted(after - final, elig),
                lost=int((transitions > 0).sum()),
                gained=int((transitions < 0).sum()),
                cases=int(transitions.size),
                pre_late=late(early - cell("F")),
                mid_late=late(mid - cell("J1")),
                full_late=late(after - cell("J")),
                mid_extra=ci(half.mean(0) * 100),
                full_extra=ci(last.mean(0) * 100),
                later_extra_mid=late(half),
                later_extra_full=late(last),
            )
    return result


if __name__ == "__main__":
    inputs = [json.loads(Path(f).read_text()) for f in sys.argv[1:-1]]
    Path(sys.argv[-1]).write_text(json.dumps(panel(*inputs), indent=2) + "\n")
