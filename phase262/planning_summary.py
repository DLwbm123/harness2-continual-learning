"""Matched scores on fresh train-side diagnostics under a fixed three-line planner."""

from collections import Counter
from pathlib import Path
import json, os, sys
import numpy as np
from analyze import ci
from joint_summary import paired, rate


def read(root, adapted):
    assert (root / "exit1").read_text().strip() == "0"
    meta = json.loads((root / "complete.json").read_text())
    assert meta["adapted"] == adapted and meta["count"] == 138
    seqs = meta["sequences"]
    tasks = sorted(seqs[0])
    assert seqs[1] == seqs[0][::-1] and len(set(tasks)) == 23
    data = {}
    for file in sorted((root / "packs").glob("*.json")):
        p = json.loads(file.read_text())
        key = p["task"], p["arm"], p["order"]
        assert key not in data and len(p["items"]) == 4
        data[key] = p
    assert len(data) == 138
    methods = ["PS", "PSg", "PSu"] if adapted else ["F", "C", "P", "A", "PC", "PN"]
    arms = {}
    for a in methods:
        packs = [[data[k, a, i] for k in tasks] for i in ([0, 1] if adapted else [2])]
        d = {
            m: np.asarray([[[r[m] for r in p["items"]] for p in order] for order in packs])
            for m in ("ok", "steps", "raw", "first_bad", "move", "capped")
        }
        for attr in ("cost", "patch"):
            d[attr] = sum((Counter(p[attr]) for g in packs for p in g), Counter())
        assert d["cost"]["calls"] == d["steps"].sum()
        assert np.isin(d["ok"], [0, 1]).all() and d["steps"].max() <= 18
        arms[a] = d
    return tasks, seqs, arms


def aggregate(topic_map, ref, adapted=None):
    tasks, seqs, d = read(ref, False)
    assert set(tasks) == set(topic_map)
    pairs = "P-F A-F C-F PC-P PC-PN PC-A PC-C PN-P A-P".split()
    if adapted is not None:
        other, seqs2, d2 = read(adapted, True)
        assert tasks == other and seqs == seqs2 and not (set(d) & set(d2))
        d.update(d2)
        pairs += "PS-P PSg-PS PSu-PS PSu-PSg PSu-PC PSu-P PSu-A PSg-PC PSg-P".split()
    metrics = {}
    for a, g in d.items():
        info = rate(g, topic_map, tasks)
        info["failed_at_limit"] = int(g["capped"].sum())
        info["format_pct"] = (
            round(100 * g["patch"]["formatted"] / g["cost"]["calls"], 4)
            if a not in ("C", "F")
            else None
        )
        metrics[a] = info

    def get(a):
        return d[a]["ok"]

    comparisons = {k: paired(*[get(a) for a in k.split("-")]) for k in pairs}
    extra = (get("PC") - get("P")) - (get("C") - get("F"))
    change = ci(100 * extra.mean((0, 2)))
    detail = {t: {a: get(a)[:, j].sum(1).tolist() for a in d} for j, t in enumerate(tasks)}
    joint = {}
    for a in ["PC", "PN"] + ([] if adapted is None else ["PS", "PSg", "PSu"]):
        stable = get("P") == get("A")
        diff = (get(a) - get("P")) * stable
        joint[a] = dict(
            stable_each_order=int(stable.sum()),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
        )
    return dict(metrics=metrics, pairs=comparisons, interaction=change, stable=joint, counts=detail)


if __name__ == "__main__":
    os.umask(0o077)
    dirs = list(map(Path, sys.argv[1:]))
    assert 1 <= len(dirs) <= 2
    src = Path("trial262/lib/scienceworld/tasks.json")
    cfg = json.loads(Path("trial264/pool.json").read_text())
    selected = {t for t, v in cfg.items() if len(v["train"]) >= 10 and len(v["dev"]) >= 5}
    mapping = {
        r["task_name"]: r["topic"]
        for r in json.loads(src.read_text())
        if r["task_name"] in selected
    }
    result = aggregate(mapping, *dirs)
    (dirs[-1] / "aggregate.json").write_text(json.dumps(result, indent=2) + "\n")
    print("ready", len(result["metrics"]), len(result["counts"]))
