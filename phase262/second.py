"""Evaluation of both task streams with split-blind fits and saved per-pack outputs."""

from pathlib import Path
import json, time
import torch
from readout import Actor
from sequence import ordering
from boost import groups, wider, install
from policy import Simulation, Databases


def write(path, s):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(s))
    part.replace(path)


def main():
    p = Path(__file__).parent
    cfg = json.loads((p / "setup.json").read_text())
    src = Path(f"trial{cfg['source']}")
    data = Path(f"trial{cfg['events']}")
    assert (data / "exit1").read_text().strip() == "0"
    saved = json.loads((data / "setup.json").read_text())
    assert all(saved[k] == cfg[k] for k in ["size", "source", "kind"])
    sim = cfg["kind"] == 1
    shots = 2 if sim else 12
    events = torch.load(data / "data.pt", map_location="cpu", weights_only=True)
    assert max(a["shot"] for a in events) < shots
    m = Actor(cfg["size"], context=8192 if sim else 12288)
    start = time.time()
    env = Simulation(src) if sim else Databases(src)
    sequences = ordering(env.tasks)
    out = p / "packs"
    out.mkdir(exist_ok=True)
    logs = {}
    stats = {}

    def run(arm, k, state=None, order=2):
        key = f"{order}_{arm}_{env.tasks.index(k):02d}"
        assert key not in stats
        file = out / (key + ".json")
        if file.exists():
            record = json.loads(file.read_text())
            assert record["task"] == k and record["arm"] == arm and record["order"] == order
            stats[key] = record["cost"]
            return
        m.reset_patch()
        if state is not None:
            if arm == "B":
                m.apply(*state, cap=10.0)
            else:
                install(m, state)
        initial = m.stats.copy()
        items = env.predict(m, k, arm)
        assert len(items) == (3 if sim else 20)
        m.reset_patch()
        cost = m.stats - initial
        write(file, dict(task=k, arm=arm, order=order, cost=cost, items=items))
        stats[key] = cost
        write(
            p / "progress.json",
            dict(count=len(stats), last=key, seconds=round(time.time() - start, 2)),
        )
        if len(stats) % 5 == 0 or len(stats) < 3:
            print(
                "packs",
                len(stats),
                key,
                round(time.time() - start, 1),
                m.stats["calls"],
                flush=True,
            )

    def current(scope, count, weighted):
        keep = [
            a
            for a in events
            if a["task"] in scope and (a["task"] != scope[-1] or a["shot"] < count)
        ]
        return groups(keep, scope, "cuda", weighted)

    try:
        wide = wider(events, "cuda")
        for k in env.tasks:
            run("F", k)
            run("B", k, wide)
            run("J1", k, current([k], shots // 2, False))
            run("J2", k, current([k], shots, False))
        for order, seq in enumerate(sequences):
            prev = None
            logs[order] = []
            for j, k in enumerate(seq):
                use = seq[: j + 1]
                run("V0", k, prev, order)
                run("V1", k, current(use, shots // 2, True), order)
                plain = current(use, shots, False)
                run("C2", k, plain, order)
                prev = current(use, shots, True)
                run("V2", k, prev, order)
                logs[order].append(
                    dict(groups=len(prev), rows=sum(len(p[0]) for p in prev.values()))
                )
            for k in env.tasks:
                run("Ce", k, plain, order)
                run("Ve", k, prev, order)
        for k in env.tasks:
            run("A", k)
        assert len(stats) == 17 * len(env.tasks)
        write(
            p / "complete.json",
            dict(
                sequences=sequences,
                training=logs,
                stats=m.stats,
                patch=m.patch_stats,
                count=len(stats),
                elapsed=time.time() - start,
            ),
        )
        print("complete", len(stats), m.stats, m.patch_stats, flush=True)
    finally:
        m.reset_patch()
        env.close()
