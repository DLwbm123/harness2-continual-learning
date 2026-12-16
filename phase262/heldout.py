"""Optional held-out diagnostics. Only run a branch after its recorded admission test."""

from collections import Counter
from pathlib import Path
import json, time
import torch

from attention import Student
from collect import pool, Batch, ask
from combine import patch, fit_head
from evaluate import write
from options import clean
from planning import DuringCommand, COMMAND
from think import plan, parse


def split(planner):
    raw = pool()
    first, last, n, expected = (13, 17, 21, 72) if planner else (9, 13, 23, 86)
    out = {}
    for k, v in raw.items():
        selected = v["train"][first:last]
        assert not set(selected) & set(v["train"][:first] + v["dev"])
        if selected:
            out[k] = selected
    assert len(out) == n and sum(map(len, out.values())) == expected
    return out


def episode_pack(m, env, k, indices, planner, head):
    log = Counter()
    tracker = None
    handle = None
    work = m.stats.copy()
    games = env.games([(k, v) for v in indices])
    if head is not None:
        if planner:
            tracker = DuringCommand(m.tok, head)
        handle = m.model.lm_head.register_forward_hook(tracker or patch(head, log))
    try:
        for _ in range(18):
            live = [g for g in games if not g.done]
            if not live:
                break
            for g in live:
                q = ask(g.view, g.past)
                if planner:
                    if tracker is not None:
                        tracker.reset()
                    text = m.greedy(plan(q), 74, ["\n\n"])
                    log["formatted"] += int(any(COMMAND.match(s) for s in text.splitlines()))
                    g.play(parse(text))
                else:
                    g.play(clean(m.greedy(q, 26, ["\n"])))
    finally:
        if handle is not None:
            handle.remove()
    if tracker is not None:
        log.update(tracker.log)
    cost = m.stats - work
    results = [g.measure() for g in games]
    assert len(results) == len(indices) and sum(a["steps"] for a in results) == cost["calls"]
    return dict(task=k, ok=[r["success"] for r in results], cost=cost, patch=log)


def main():
    root = Path(__file__).parent
    config = json.loads((root / "setup.json").read_text())
    planner = config["planner"]
    source = Path("trial" + str(config.get("source", 288))) if planner else Path("trial286")
    if planner and "source" in config:
        assert json.loads((source / "setup.json").read_text())["strict"]
    assert (source / "exit1").read_text().strip() == "0"
    meta = json.loads((source / "complete.json").read_text())
    assert meta["gate"]["continue_run"]
    cases = split(planner)
    tasks = sorted(cases)
    torch.set_num_threads(2)
    start = time.time()
    out = root / "packs"
    out.mkdir()
    total = Counter()
    touched = Counter()
    done = set()
    m = Student()
    env = Batch(4)

    def evaluate(a, t, head=None, o=2):
        key = f"{o}_{a}_{tasks.index(t):02d}"
        assert key not in done
        packet = episode_pack(m, env, t, cases[t], planner, head)
        packet.update(order=o, arm=a)
        write(out / (key + ".json"), packet)
        total.update(packet["cost"])
        touched.update(packet["patch"])
        done.add(key)
        elapsed = round(time.time() - start, 2)
        write(root / "progress.json", dict(count=len(done), last=key, seconds=elapsed))
        if len(done) % 4 == 0 or len(done) < 3:
            print("packs", len(done), key, elapsed, total["calls"], flush=True)

    try:
        if planner:
            from interactions import gate, match

            bank = torch.load(source / "points.pt", weights_only=True, map_location="cpu")
            training = sorted(pool())
            assert bank["random"] == match(bank, training) and gate(bank) == meta["gate"]

            def head(indices, removed=None):
                points = bank["anchors"] + [bank["edits"][i] for i in indices]
                return fit_head(points, [t for t in training if t != removed])

            configs = {
                "MA": head(range(len(bank["edits"]))),
                "MR": head(bank["random"]),
                "ME": head(bank["verified"]),
            }
            for t in tasks:
                evaluate("P", t)
            for t in tasks:
                for a, h in configs.items():
                    evaluate(a, t, h)
                evaluate("MX", t, head(bank["verified"], t))
            for t in tasks:
                evaluate("A", t)
            assert len(done) == 126 and touched["command_starts"] > 0
        else:
            from preserve import training as source_data, capture, protect, load

            types, orders, rows = source_data()
            assert tasks == types
            base = capture(m, rows)
            old = fit_head(base["points"], tasks)
            for o, seq in enumerate(orders):
                load(m, o, seq, tasks)
                current = capture(m, rows)
                k, p, report = protect(old, current["points"], current["anchors"], device="cuda")
                assert report["maximum"] < 1e-5
                for t in tasks:
                    for a, h in [("S", None), ("Sg", old), ("Sk", k), ("Sp", p)]:
                        evaluate(a, t, h, o)
            assert len(done) == 184 and touched["checked"] > 0
        write(
            root / "complete.json",
            dict(
                count=len(done),
                planner=planner,
                elapsed=time.time() - start,
                stats=total,
                patch=touched,
            ),
        )
        print("complete", len(done), total, flush=True)
    finally:
        env.close()
