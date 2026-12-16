"""Remove the full topic from the training pool, then test on previously unused variations."""

from pathlib import Path
from collections import defaultdict
import json, time, random, torch
from confirm import Independent, orders
from collect import ask, pool, Batch
from boost import groups, install
from options import clean
from evaluate import write


def split():
    all_tasks = pool()
    metadata = json.loads(Path("trial262/lib/scienceworld/tasks.json").read_text())
    mapping = {t["task_name"]: t["topic"] for t in metadata if t["task_name"] in all_tasks}
    assert len(mapping) == 23
    tests = {}
    for k, parts in all_tasks.items():
        dev = parts["dev"].copy()
        random.Random("262/" + k).shuffle(dev)
        if len(dev) >= 29:
            tests[k] = dev[13:29]
            assert not set(tests[k]) & set(parts["train"] + dev[:13])
    assert len(tests) == 15 and len(set(mapping[t] for t in tests)) == 5
    return mapping, tests


def shuffle(rows, seed):
    out = [dict(r) for r in rows]
    by_group = defaultdict(list)
    for j, r in enumerate(rows):
        by_group[r["neg"], r["position"] == 0].append(j)
    rng = random.Random(seed)
    altered = 0
    for idx in by_group.values():
        source = idx.copy()
        rng.shuffle(source)
        for i, j in zip(idx, source, strict=True):
            out[i]["x"] = rows[j]["x"]
            altered += int(i != j)
    return out, altered


def trial(model, b, k, vs, arm, state):
    # Assignment comes from a fitted state only. Task name and family id are
    # not arguments of the action policy.
    results = []
    for j in range(0, len(vs), 8):
        envs = b.games([(k, i) for i in vs[j : j + 8]])
        model.reset_patch()
        if state is not None and arm != "T":
            install(model, state, constant=arm == "N")
        for t in range(18):
            active = [i for i, g in enumerate(envs) if not g.done]
            if not active:
                break
            if t == 1:
                if arm == "E":
                    model.reset_patch()
                if arm == "T":
                    install(model, state)
            q = [ask(envs[i].view, envs[i].past) for i in active]
            actions = model.generate(q, 26, ["\n"])
            for i, a in zip(active, actions, strict=True):
                envs[i].play(clean(a))
        model.reset_patch()
        for g in envs:
            z = g.measure()
            hit = next((j + 1 for j, s in enumerate(g._marks) if s == 100), None)
            assert int(hit is not None) == z["success"]
            results.append(
                dict(
                    ok=z["success"],
                    steps=z["steps"],
                    raw=z["end"],
                    first_bad=int(z["steps"] == 1 and z["end"] < 0),
                    move=int(g.past[0][0].startswith(("go to ", "teleport to "))),
                    by3=int(hit is not None and hit <= 3),
                    by6=int(hit is not None and hit <= 6),
                    by12=int(hit is not None and hit <= 12),
                )
            )
    assert len(results) == 16
    return results


def main():
    p = Path(__file__).parent
    out = p / "packs"
    out.mkdir(exist_ok=True)
    mapping, tests = split()
    rows = torch.load("trial269/data.pt", map_location="cpu", weights_only=True)
    assert set(r["task"] for r in rows) == set(mapping)
    model = Independent()
    batch = Batch(8)
    full = sorted(mapping)
    streams = orders(full)
    elapsed = time.time()
    rng_seeds = (227, 381, 592)
    done = 0
    log = {}

    def run(k, a, state):
        nonlocal done
        key = f"{sorted(tests).index(k):02d}_{a}"
        file = out / (key + ".json")
        if not file.exists():
            begin = model.stats.copy()
            items = trial(model, batch, k, tests[k], a, state)
            write(
                file, dict(task=k, topic=mapping[k], arm=a, items=items, cost=model.stats - begin)
            )
        else:
            obj = json.loads(file.read_text())
            assert obj["task"] == k and obj["arm"] == a and len(obj["items"]) == 16
        done += 1
        seconds = round(time.time() - elapsed, 1)
        write(p / "progress.json", dict(last=key, count=done, seconds=seconds))
        if done < 3 or done % 5 == 0:
            print("packs", done, key, seconds, model.stats["calls"], flush=True)

    try:
        c = groups(rows, full, "cuda", False)
        for topic in sorted(set(mapping[t] for t in tests)):
            target = sorted(k for k in tests if mapping[k] == topic)
            keys = [k for k in full if mapping[k] != topic]
            subset = [r for r in rows if r["task"] in keys]
            assert not set(target) & set(keys) and all(mapping[r["task"]] != topic for r in subset)
            y = groups(subset, keys, "cuda", False)
            z = groups([dict(r, x=torch.ones(1)) for r in subset], keys, "cuda", False)
            controls = [shuffle(subset, s) for s in rng_seeds]
            shuffled = [groups(q, keys, "cuda", False) for q, count in controls]
            weighted = [
                groups(subset, [k for k in seq if k in keys], "cuda", True) for seq in streams
            ]
            log[topic] = dict(
                sources=len(keys),
                targets=len(target),
                points=len(subset),
                moved=[q for _, q in controls],
            )
            for k in target:
                x = groups(
                    [r for r in rows if r["task"] != k], [t for t in full if t != k], "cuda", False
                )
                for arm, state in [
                    ("F", None),
                    ("C", c),
                    ("X", x),
                    ("Y", y),
                    ("N", z),
                    ("E", y),
                    ("T", y),
                ]:
                    run(k, arm, state)
                for j, w in enumerate(shuffled):
                    run(k, f"U{j}", w)
                for j, w in enumerate(weighted):
                    run(k, f"W{j}", w)
                run(k, "A", None)
        assert done == 225
        write(
            p / "complete.json",
            dict(
                count=done,
                stats=model.stats,
                patch=model.patch_stats,
                detail=log,
                elapsed=time.time() - elapsed,
            ),
        )
        print("complete", done, flush=True)
    finally:
        model.reset_patch()
        batch.close()
