"""Matched endpoint, forgetting and history-length contrasts from numeric measures."""

from pathlib import Path
import json, sys
import numpy as np


def ci(a):
    a = np.asarray(a, dtype=float)
    rng = np.random.default_rng(262)
    sim = a[rng.integers(len(a), size=(10000, len(a)))].mean(axis=1)
    return [round(float(v), 4) for v in (a.mean(), *np.percentile(sim, [2.5, 97.5]))]


def analyze(raw):
    data = raw["data"]
    tasks = sorted(data)
    orders = raw["sequences"]
    assert sorted(orders[0]) == tasks and orders[1] == orders[0][::-1]
    n = len(tasks)
    second = "B" in data[tasks[0]]
    sim = "end" in data[tasks[0]]["F"][0]
    names = ["F", "A", "I1", "I2", "P", "H", "D0", "D1", "D2", "S2", "R2", "Se", "Re", "De"]
    if second:
        names = ["F", "A", "J1", "J2", "B", "V0", "V1", "V2", "C2", "Ce", "Ve"]

    def values(arm, metric="success"):
        def read(k, a):
            return [
                max(0, e["end"])
                if metric == "clipped"
                else int(e["end"] < 0)
                if metric == "negative"
                else e[metric]
                for e in data[k][a]
            ]

        return np.array(
            [[read(k, arm if arm in data[k] else arm + str(o)) for k in tasks] for o in range(2)],
            dtype=float,
        )

    v = {name: values(name) for name in names}
    m = v["F"].shape[-1]

    def per_task(a):
        return 100 * a.mean(axis=(0, 2))

    def pp(a):
        return round(float(100 * np.mean(a)), 4)

    def paired(a, b):
        diff = a - b
        return dict(
            gain_ci=ci(per_task(diff)),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            affected=int(((diff != 0).any(axis=(0, 2))).sum()),
            per_order=[pp(x) for x in diff],
        )

    def compare(x, y):
        return paired(v[x], v[y])

    scores = {}
    for name in names:
        a = v[name]
        scores[name] = dict(
            rate=pp(a),
            correct=int(a.sum()),
            n=int(a.size),
            per_order=[pp(x) for x in a],
            change_vs_F=pp(values(name, "different")),
        )
        if sim:
            scores[name].update(
                negative=pp(values(name, "negative")),
                steps=round(float(values(name, "steps").mean()), 4),
                raw=round(float(values(name, "end").mean()), 4),
                clipped=round(float(values(name, "clipped").mean()), 4),
                peak=round(float(values(name, "peak").mean()), 4),
            )
        else:
            scores[name].update(executable=pp(values(name, "executable")))
            for metric in ["reference_ok", "nonempty"]:
                mask = values(name, metric) > 0
                scores[name][metric] = dict(
                    n=int(mask.sum()), rate=pp(a[mask]) if mask.any() else None
                )
        if name in data[tasks[0]]:
            # Frozen, independent and prompt-only arms were each executed only once.
            scores[name]["correct"] //= 2
            scores[name]["n"] //= 2
            if not sim:
                for metric in ["reference_ok", "nonempty"]:
                    scores[name][metric]["n"] //= 2
    pairs = [
        "De F",
        "De Se",
        "De Re",
        "De I2",
        "De H",
        "De P",
        "Re F",
        "Se F",
        "D0 F",
        "D1 I1",
        "D2 I2",
        "I2 F",
        "D2 S2",
        "D2 R2",
        "P F",
        "H F",
        "A F",
        "S2 F",
        "R2 F",
        "I1 F",
    ]
    if second:
        pairs = [
            "Ve F",
            "Ve Ce",
            "Ve B",
            "Ve J2",
            "Ce F",
            "B F",
            "Ce B",
            "V0 F",
            "V1 J1",
            "V2 J2",
            "J2 F",
            "V2 C2",
            "A F",
            "C2 F",
            "J1 F",
        ]
    contrasts = {}
    for u in pairs:
        x, y = u.split()
        obj = compare(x, y)
        if x in data[tasks[0]] and y in data[tasks[0]]:
            for k in ["wins", "losses"]:
                obj[k] //= 2
        contrasts[u.replace(" ", "-")] = obj
    # Each order excludes its own final task. Endpoints have one less observation
    # than middle tasks. Resample tasks, pooling the eligible counts within clusters.
    pos = np.array([[seq.index(t) for t in tasks] for seq in orders])
    eligible = pos < n - 1
    forget = {}
    for name in "CV" if second else "SRD":
        before, after = v[name + "2"], v[name + "e"]
        delta = before - after
        signs = delta[eligible]
        count = eligible.sum(axis=0) * m
        nums = (eligible * delta.sum(axis=2)).sum(axis=0)
        idx = np.random.default_rng(262).integers(n, size=(10000, n))
        s = 100 * nums[idx].sum(axis=1) / count[idx].sum(axis=1)
        forget[name] = dict(
            after_learning=pp(before[eligible]),
            end=pp(after[eligible]),
            drop=pp(signs),
            ci=[round(float(a), 4) for a in np.percentile(s, [2.5, 97.5])],
            lost=int((signs > 0).sum()),
            gained=int((signs < 0).sum()),
            n=int(signs.size),
            first_half_drop=pp(delta[pos < n // 2]),
            per_order=[pp(delta[j, eligible[j]]) for j in range(2)],
        )
    # Same task in two positions. No comparisons between inherently different tasks.
    low, high = pos.argmin(0), pos.argmax(0)
    loc = np.flatnonzero(pos[0] != pos[1])

    def matched(delta):
        early = delta[low[loc], loc].mean(axis=1)
        late = delta[high[loc], loc].mean(axis=1)
        return dict(
            early=pp(early),
            late=pp(late),
            late_minus_early_ci=ci(100 * (late - early)),
            tasks=len(loc),
            better=int((late > early + 1e-8).sum()),
            worse=int((late < early - 1e-8).sum()),
        )

    if second:
        for i in ["0", "1", "2"]:
            v["D" + i] = v["V" + i]
        for i in ["1", "2"]:
            v["I" + i] = v["J" + i]
    speed = dict(
        pre=matched(v["D0"] - v["F"]),
        mid=matched(v["D1"] - v["I1"]),
        post=matched(v["D2"] - v["I2"]),
        extra_mid=matched((v["D1"] - v["D0"]) - (v["I1"] - v["F"])),
        extra_post=matched((v["D2"] - v["D0"]) - (v["I2"] - v["F"])),
        mid_acquisition_ci=ci(per_task((v["D1"] - v["D0"]) - (v["I1"] - v["F"]))),
        post_acquisition_ci=ci(per_task((v["D2"] - v["D0"]) - (v["I2"] - v["F"]))),
    )
    per = {}
    for j, k in enumerate(tasks):
        per[k] = {
            "positions": (pos[:, j] + 1).tolist(),
            "correct": {a: [int(t) for t in v[a][:, j].sum(axis=1)] for a in names},
        }
    cost = raw["costs"]
    return dict(
        tasks=n,
        unique=n * m,
        items_per_task=m,
        scores=scores,
        contrasts=contrasts,
        forget=forget,
        learning=speed,
        per_task=per,
        errors=raw["errors"],
        costs=cost,
    )


if __name__ == "__main__":
    a = analyze(json.loads(Path(sys.argv[1]).read_text()))
    Path(sys.argv[2]).write_text(json.dumps(a, indent=2) + "\n")
