"""Can a head shared across native tokens recover a missing action without harming anchors?"""

from collections import Counter
from pathlib import Path
import json, sys
import torch
from confirm import orders
from fit import Rows, fit


def trial(rows, seq):
    history = []
    details = {}
    total = Counter()
    for t in seq:
        now = [r for r in rows if r["task"] == t]
        edits = [r for r in history if r["pos"] != r["neg"]]
        known = {r["neg"] for r in edits}
        columns = sorted({r["pos"] for r in edits})
        stats = Counter()
        if columns:
            design = Rows(history, device="cpu")
            y = torch.zeros((len(history), len(columns)), dtype=design.x.dtype)
            for j, r in enumerate(history):
                if r["pos"] != r["neg"]:
                    y[j, columns.index(r["pos"])] = 2.0
            matrix = fit(design.x, y, design.q)
        for r in now:
            a, b = r["pos"], r["neg"]
            if b in known:
                continue
            stats["candidate"] += 1
            stats["anchor"] += int(a == b)
            stats["possible"] += int(a != b and a in columns and r["gap"] < 22.0)
            if not columns:
                continue
            scores = r["x"].double() @ matrix
            stable = 0.0
            if b in columns:
                idx = columns.index(b)
                stable = max(0.0, float(scores[idx]))
                scores[idx] = -torch.inf
            raw, j = scores.max(0)
            support = float(raw) - stable
            if support <= 1:
                continue
            stats["proposed"] += 1
            if columns[int(j)] != a:
                stats["risk"] += 1
                stats["anchor_risk"] += int(a == b)
            elif min(22.0, min(support, 1.5) * (r["gap"] + 0.65)) > r["gap"]:
                stats["recovered"] += 1
            else:
                stats["capped"] += 1
        assert stats["proposed"] == stats["recovered"] + stats["risk"] + stats["capped"]
        assert stats["recovered"] <= stats["possible"]
        details[t] = dict(stats)
        total.update(stats)
        history.extend(now)
    assert len(history) == len(rows)
    return dict(overall=total, tasks=details)


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    assert (folder / "exit1").read_text().strip() == "0"
    rows = torch.load(folder / "data.pt", map_location="cpu", weights_only=True)
    seqs = orders({r["task"] for r in rows})
    assert len(rows) == 136 and len(seqs[0]) == 23
    results = [trial(rows, seq) for seq in seqs]
    total = sum((s["overall"] for s in results), Counter())
    increased = sum(v["overall"]["recovered"] > 0 for v in results)
    types = {t for v in results for t, r in v["tasks"].items() if r.get("recovered", 0) > 0}
    passed = (
        increased >= 3
        and len(types) >= 2
        and total["recovered"] > total["risk"]
        and not total["anchor_risk"]
    )
    summary = dict(
        increased=increased, types=len(types), passed=passed, total=total, results=results
    )
    (folder / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(passed, len(types), increased, dict(total))
    for v in results:
        print(dict(v["overall"]))
