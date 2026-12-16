"""Evaluate stored low-rank parameters and readouts fitted before/after their updates."""

from pathlib import Path
from collections import Counter
import json, time
import torch
import torch.nn.functional as F

from attention import Student
from boost import groups
from collect import ask, Batch
from evaluate import write
from options import clean
from records import scenes
from sequence import ordering
from topics import split


@torch.no_grad()
def probes(model, rows):
    """One teacher-forced pass per training command. Never include the next target as input."""
    events = []
    cost = Counter()
    capture = []

    def read(layer, args):
        x = args[0]
        assert x.shape[0] == 1 and x.ndim == 3
        capture.append(x[0].float())

    handle = model.model.lm_head.register_forward_pre_hook(read)
    try:
        for index, row in rows:
            tgt = model.tok.encode(row["label"], add_special_tokens=False)
            x = model.encode(row["prompt"]) + tgt[:-1]
            assert 1 <= len(tgt) < 60 and len(x) < 8192
            logits = (
                model.model(
                    input_ids=torch.tensor([x], device=model.model.lm_head.weight.device),
                    use_cache=False,
                    logits_to_keep=len(tgt),
                )
                .logits[0]
                .float()
            )
            assert len(capture) == 1
            hidden = capture.pop()[-len(tgt) :]
            assert hidden.shape[0] == logits.shape[0] == len(tgt)
            predicted = logits.argmax(-1).tolist()
            diff = next((j for j, token in enumerate(tgt) if token != predicted[j]), None)
            for j in [0] if not diff else [0, diff]:
                pos, neg = tgt[j], predicted[j]
                gap = float(logits[j, neg] - logits[j, pos])
                assert 0 <= gap < float("inf")
                events.append(
                    dict(
                        index=index,
                        task=row["task"],
                        shot=row["shot"],
                        x=F.normalize(hidden[j], dim=0).cpu(),
                        position=j,
                        quality=row["quality"],
                        pos=pos,
                        neg=neg,
                        gap=gap,
                    )
                )
            cost.update(
                commands=1,
                tokens=len(x),
                first_conflict=int(diff == 0),
                conflicts=int(diff is not None),
            )
    finally:
        handle.remove()
    assert sum(r["pos"] != r["neg"] for r in events) == cost["conflicts"]
    assert all(torch.isfinite(r["x"]).all() for r in events)
    return events, cost


def fit_head(events, allowed, device="cuda"):
    subset = [r for r in events if r["task"] in allowed]
    matrices = groups(subset, sorted(allowed), "cpu", False)
    out = {}
    for native, (alts, mat) in matrices.items():
        assert len(alts) == mat.shape[1] and len(set(alts)) == len(alts)
        assert native not in alts and torch.isfinite(mat).all()
        out[native] = (torch.tensor(alts, device=device), mat.to(device))
    return out


def drift(old, new, allowed):
    def changed(rows):
        return {
            r["index"]: (r["position"], r["neg"])
            for r in rows
            if r["task"] in allowed and r["pos"] != r["neg"]
        }

    a, b = changed(old), changed(new)
    same = sum(a[i] == b[i] for i in a.keys() & b.keys())
    return dict(
        before=len(a),
        after=len(b),
        removed=len(a.keys() - b.keys()),
        emerged=len(b.keys() - a.keys()),
        same=same,
        changed=len(a.keys() & b.keys()) - same,
    )


def patch(head, measurements):
    """The active condition is always the unmodified top token in the current model."""

    def hook(layer, args, out):
        assert out.ndim == 3 and out.shape[:2] == (1, 1)
        logits = out[0, 0]
        native = int(logits.argmax())
        measurements.update(checked=1)
        if native not in head:
            return out
        alt, w = head[native]
        x = F.normalize(args[0][0, -1].float(), dim=0)
        scores = logits.float().clone()
        gap = scores[native] - scores[alt]
        contribution = ((gap + 0.65) * (x @ w).clamp(0, 1.5)).clamp_max(22.0)
        scores[alt] = scores[alt] + contribution
        measurements.update(eligible=1, changed=int(int(scores.argmax()) != native))
        return scores[None, None, :]

    return hook


def play(model, batch, k, variations, head):
    start = model.stats.copy()
    marks = Counter()
    handle = None
    if head is not None:
        handle = model.model.lm_head.register_forward_hook(patch(head, marks))
    results = []
    try:
        for start_at in range(0, len(variations), 8):
            games = batch.games([(k, i) for i in variations[start_at : start_at + 8]])
            for step in range(18):
                active = [g for g in games if not g.done]
                if not active:
                    break
                prompts = [ask(g.view, g.past) for g in active]
                actions = model.generate(prompts, 26, ["\n"])
                for g, action in zip(active, actions, strict=True):
                    g.play(clean(action))
            for g in games:
                z = g.measure()
                results.append(
                    dict(
                        ok=z["success"],
                        steps=z["steps"],
                        raw=z["end"],
                        first_bad=int(z["steps"] == 1 and z["end"] < 0),
                        move=int(g.past[0][0].startswith(("go to ", "teleport to "))),
                    )
                )
    finally:
        if handle is not None:
            handle.remove()
    cost = model.stats - start
    assert len(results) == 16 and sum(r["steps"] for r in results) == cost["calls"]
    if head is not None:
        assert marks["checked"] >= cost["calls"]
    return dict(items=results, cost=cost, patch=marks)


def main():
    torch.set_num_threads(2)
    root = Path(__file__).parent
    cfg = json.loads((root / "setup.json").read_text())
    run = Path(f"trial{cfg['training']}")
    assert (run / "exit1").read_text().strip() == "0"
    meta = json.loads((run / "complete.json").read_text())
    instant = cfg["moment"] == "immediate"
    assert cfg["moment"] in ("immediate", "final")
    if instant:
        assert Path("trial282/exit1").read_text().strip() == "0"
        assert json.loads(Path("trial282/complete.json").read_text())["count"] == 315
    mapping, tests = split()
    tasks = sorted(mapping)
    seqs = ordering(tasks)
    assert seqs == meta["sequences"] and len(tests) == 15
    bank = scenes(Path("trial267"))
    rows = list(enumerate(r for group in bank.values() for r in group))
    assert len(rows) == 109 and set(bank) == set(tasks)
    out = root / "packs"
    out.mkdir(exist_ok=True)
    start = time.time()
    m = Student()
    base, cost = probes(m, rows)
    report = {"base": cost}
    batch = Batch(8)
    done = set()
    total = Counter()
    hooks = Counter()

    def run_one(k, arm, order, head=None):
        key = f"{order}_{arm}_{tasks.index(k):02d}"
        assert key not in done
        file = out / (key + ".json")
        if not file.exists():
            packet = play(m, batch, k, tests[k], head)
            packet.update(task=k, topic=mapping[k], arm=arm, order=order)
            write(file, packet)
        else:
            packet = json.loads(file.read_text())
            assert (packet["task"], packet["order"], packet["arm"]) == (k, order, arm)
            assert len(packet["items"]) == 16
        total.update(packet["cost"])
        hooks.update(packet["patch"])
        done.add(key)
        s = round(time.time() - start, 1)
        write(root / "progress.json", dict(last=key, count=len(done), seconds=s))
        if len(done) <= 2 or len(done) % 5 == 0:
            print("packs", len(done), key, s, total["calls"], flush=True)

    def load(o, a, last):
        key = f"{o}_{a}2_{tasks.index(last):02d}"
        state = torch.load(run / "states" / (key + ".pt"), map_location="cpu", weights_only=True)
        m.put(state)

    def refresh(tag, scope):
        seen = [(i, r) for i, r in rows if r["task"] in scope]
        items, work = probes(m, seen)
        changes = drift(base, items, scope)
        assert changes["after"] == work["conflicts"]
        report[tag] = dict(cost=work, drift=changes)
        return fit_head(items, scope)

    try:
        if not instant:
            old = fit_head(base, tasks)
            for k in sorted(tests):
                run_one(k, "F", 2)
            for k in sorted(tests):
                run_one(k, "C", 2, old)
            for o, seq in enumerate(seqs):
                for a in "SRD":
                    load(o, a, seq[-1])
                    updated = refresh(f"{o}_{a}", seq)
                    for k in sorted(tests):
                        run_one(k, a, o)
                        run_one(k, a + "g", o, old)
                        run_one(k, a + "u", o, updated)
            m.put()
            for k in sorted(tests):
                run_one(k, "A", 2)
        else:
            for o, seq in enumerate(seqs):
                for j, k in enumerate(seq):
                    if k not in tests:
                        continue
                    scope = seq[: j + 1]
                    old = fit_head(base, scope)
                    m.put()
                    run_one(k, "C", o, old)
                    load(o, "S", k)
                    updated = refresh(f"{o}_{j:02d}", scope)
                    run_one(k, "S", o)
                    run_one(k, "Sg", o, old)
                    run_one(k, "Su", o, updated)
                    for a in "RD":
                        load(o, a, k)
                        run_one(k, a, o)
        assert len(done) == (180 if instant else 315) and hooks["changed"] > 0
        write(
            root / "complete.json",
            dict(
                count=len(done),
                sequences=seqs,
                stats=total,
                patch=hooks,
                probes=report,
                elapsed=time.time() - start,
                peak=int(torch.cuda.max_memory_allocated()),
                moment=cfg["moment"],
            ),
        )
        print("complete", len(done), total, flush=True)
    finally:
        batch.close()
