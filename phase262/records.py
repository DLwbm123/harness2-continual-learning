"""Build task-local pseudo-labels, independent of stream order and evaluation."""

import json
from pathlib import Path
from collections import Counter
import torch, time
from readout import Actor, sample


def scenes(source):
    from collect import pool

    spec = pool()
    tasks = {k: [] for k in spec}
    seen = set()
    for line in (source / "plan.jsonl").read_text().splitlines():
        game = json.loads(line)
        k = game["task"]
        i = spec[k]["train"][1:3].index(game["v"])
        assert (k, i) not in seen
        seen.add((k, i))
        used = set()
        for r in game["rows"]:
            a = r["pick"]
            if (
                not r["legal"]
                or r["seen"]
                or a in used
                or a.startswith(("look around", "inventory", "task description", "wait"))
            ):
                continue
            used.add(a)
            tasks[k].append(
                dict(
                    task=k,
                    shot=i,
                    prompt=r["q"],
                    label=a,
                    quality=1.0 if r["changed"] else 0.35,
                    key=r["goal"],
                )
            )
            if len(used) == 8:
                break
    assert len(seen) == len(spec) * 2
    return tasks


def queries(source):
    from database import DATA, question

    spec = json.loads((DATA / "learn.json").read_text())
    tasks = {k: [] for k in spec}
    bank = [json.loads(s) for s in (source / "bank.jsonl").read_text().splitlines()]
    assert len(bank) == 132
    lookup = {(a["task"], a["i"]): a for a in bank}
    ok = {"has rows", "no rows", "only nulls"}
    for k, items in spec.items():
        for i, row in enumerate(items):
            b = lookup[k, row["i"]]
            if b["after"] not in ok:
                continue
            label = b["review"]
            quality = 0.35
            if b["after"] == "has rows":
                if b["before"] not in ok:
                    quality = 1.0
                elif b["before"] != "has rows":
                    quality = 0.65
            elif b["before"] == "has rows":
                label = b["draft"]
            tasks[k].append(
                dict(
                    task=k,
                    shot=i,
                    prompt=question(k, row),
                    label=label,
                    quality=quality,
                    key=row["q"],
                )
            )
    return tasks


def main():
    p = Path(__file__).parent
    cfg = json.loads((p / "setup.json").read_text())
    src = Path(f"trial{cfg['source']}")
    assert (src / "exit1").read_text().strip() == "0"
    sim = cfg["kind"] == 1
    examples = (scenes if sim else queries)(src)
    m = Actor(cfg["size"], context=8192 if sim else 12288)
    start = time.time()
    events = []
    stats = {}
    for j, (task, group) in enumerate(examples.items()):
        log = Counter(labels=len(group), points=0, edits=0)
        for r in group:
            pts = sample(
                m, r["prompt"], r["label"], r["quality"], limit=2 if sim else 4, stop_first=sim
            )
            for a in pts:
                a.update(task=task, shot=r["shot"])
                log["points"] += 1
                log["edits"] += int(a["pos"] != a["neg"])
            events.extend(pts)
        stats[task] = log
        (p / "progress.json").write_text(json.dumps(stats))
        print("collected", j + 1, round(time.time() - start, 1), dict(log), flush=True)
    assert events and all(torch.isfinite(r["x"]).all() for r in events)
    # Exercise installation and removal using a training prefix. No scoring or labels from held rows.
    item = next(a for group in examples.values() for a in group)
    prefix = m.encode(item["prompt"])
    x, s, t = m.point(prefix)
    idx = torch.tensor([t], device=x.device)
    m.apply(idx, (-x * 2.0)[:, None])
    got = []
    h = m.layer.register_forward_hook(lambda mod, args, out: got.append(float(out[0, t])))
    m.llm.generate(
        [dict(prompt_token_ids=prefix)], m.params(temperature=0, max_tokens=1), use_tqdm=False
    )
    h.remove()
    m.reset_patch()
    x2, s2, t2 = m.point(prefix)
    change = float(s[t]) - got[0]
    assert t2 == t and abs(change - 2.0) < 0.2 and abs(float(s2[t] - s[t])) < 0.2, (t, t2, change)
    torch.save(events, p / "data.pt")
    (p / "complete.json").write_text(
        json.dumps(
            dict(diagnostics=stats, elapsed=time.time() - start, stats=m.stats, check=change)
        )
    )
    print(
        "ready",
        len(events),
        "edits",
        sum(r["pos"] != r["neg"] for r in events),
        "check",
        change,
        flush=True,
    )
