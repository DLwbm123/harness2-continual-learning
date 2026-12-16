"""Refit the readout around the prior, with soft or exact prefix protection."""

from collections import defaultdict, Counter
from pathlib import Path
import json, time
import torch
import torch.nn.functional as F

from attention import Student
from combine import fit_head, probes
from fit import fit
from records import scenes
from sequence import ordering
from evaluate import write


def protect(old, corrections, anchors, device="cpu"):
    """Fit each native token separately. Only previously selected alternatives are stored."""
    errors = defaultdict(list)
    safe = defaultdict(list)
    for r in corrections:
        if r["pos"] != r["neg"]:
            errors[r["neg"]].append(r)
    for r in anchors:
        assert r["pos"] == r["neg"]
        safe[r["neg"]].append(r)
    soft, hard = {}, {}
    maximum = 0.0
    rows = 0
    for native in sorted(set(errors) | set(old)):
        e, a = errors[native], safe[native]
        previous = old[native][0].tolist() if native in old else []
        active = {r["pos"] for r in e}
        alts = sorted(set(previous) | active)
        assert alts and native not in alts
        dim = old[native][1].shape[0] if previous else e[0]["x"].numel()
        g = torch.zeros((dim, len(alts)), dtype=torch.float64)
        if previous:
            g[:, [alts.index(j) for j in previous]] = old[native][1].double().cpu()
        x = torch.stack([r["x"] for r in e + a]).cpu().double() if e or a else g.new_empty((0, dim))
        q = g.new_tensor([r["quality"] for r in e + a])
        y = g.new_zeros((len(x), len(alts)))
        for j, r in enumerate(e):
            assert 0.0 < r["quality"] <= 1.0
            y[j] = g.new_tensor([int(t in active) + int(t == r["pos"]) for t in alts])
        unconstrained = fit(x, y, q, g)
        basis = x[len(e) :]
        updated = g
        support = x[: len(e)]
        if a:
            _, singular, vt = torch.linalg.svd(basis, full_matrices=False)
            good = singular > singular[0] * max(basis.shape) * torch.finfo(basis.dtype).eps
            v = vt[good]
            updated = g - v.T @ (v @ g)
            support = support - (support @ v.T) @ v
        result = fit(support, y[: len(e)], q[: len(e)], updated)
        assert torch.isfinite(unconstrained).all() and torch.isfinite(result).all()
        result = result.float()
        if a:
            rows += len(a)
            maximum = max(maximum, float((basis @ result.double()).abs().max()))
        ids = torch.tensor(alts, device=device)
        soft[native] = ids, unconstrained.float().to(device)
        hard[native] = ids, result.to(device)
    assert maximum < 1e-5
    return soft, hard, dict(constrained=rows, maximum=maximum)


@torch.no_grad()
def capture(model, rows):
    """Record scores only for training vocabulary and the actual native choice."""
    vocab = sorted(
        {i for _, r in rows for i in model.tok.encode(r["label"], add_special_tokens=False)}
    )
    targets = torch.tensor(vocab, device=model.model.lm_head.weight.device)
    events = {}
    anchors = []

    def hook(layer, args, out):
        index, row = rows[len(events)]
        target = model.tok.encode(row["label"], add_special_tokens=False)
        logits = out[0].float()
        assert logits.shape[0] == len(target)
        hidden = F.normalize(args[0][0, -len(target) :].float(), dim=1).cpu()
        best, native = logits.max(dim=1)
        top, ids = best.tolist(), native.tolist()
        selected = logits.index_select(1, targets).cpu()
        history = []
        prefix = True
        for j, truth in enumerate(target):
            item = dict(
                task=row["task"],
                index=index,
                position=j,
                quality=row["quality"],
                pos=truth,
                neg=ids[j],
                best=top[j],
                scores=selected[j],
                x=hidden[j],
            )
            history.append(item)
            prefix = prefix and truth == ids[j]
            if prefix:
                anchors.append(item)
        events[index] = history

    handle = model.model.lm_head.register_forward_hook(hook)
    try:
        points, work = probes(model, rows)
    finally:
        handle.remove()
    assert len(events) == len(rows)
    for r in points:
        z = events[r["index"]][r["position"]]
        assert (r["pos"], r["neg"]) == (z["pos"], z["neg"])
        assert torch.allclose(r["x"], z["x"], rtol=2e-5, atol=2e-6)
    return dict(points=points, anchors=anchors, events=events, vocab=vocab, cost=work)


def selected(point, head, lookup):
    """Same top-token change as combine.patch, including vocabulary-index tie breaking."""
    b = point["neg"]
    if b not in head:
        return b
    ids, w = head[b]
    choices = ids.tolist()
    scores = point["scores"][[lookup[j] for j in choices]]
    bonus = ((point["best"] - scores + 0.65) * (point["x"] @ w).clamp(0, 1.5)).clamp_max(22.0)
    value, index = (scores + bonus).max(dim=0)
    choice = choices[int(index)]
    if float(value) > point["best"] or (float(value) == point["best"] and choice < b):
        return choice
    return b


def diagnostics(base, updated, tasks):
    assert base["vocab"] == updated["vocab"]
    lookup = {v: i for i, v in enumerate(base["vocab"])}
    assert base["events"].keys() == updated["events"].keys()
    result = {}
    peak = 0.0
    count = 0
    for task in tasks:
        scope = [t for t in tasks if t != task]
        keep = [r for r in updated["points"] if r["task"] in scope]
        pfx = [r for r in updated["anchors"] if r["task"] in scope]
        g = fit_head(base["points"], scope, device="cpu")
        u = fit_head(keep, scope, device="cpu")
        k, p, validation = protect(g, keep, pfx)
        peak = max(peak, validation["maximum"])
        count += validation["constrained"]
        heads = dict(S={}, g=g, u=u, k=k, p=p)
        metrics = {name: Counter() for name in heads}
        for i, items in updated["events"].items():
            if items[0]["task"] != task:
                continue
            frozen = all(r["pos"] == r["neg"] for r in base["events"][i])
            native = all(r["pos"] == r["neg"] for r in items)
            group = (
                ("kept" if frozen else "acquired")
                if native
                else ("regressed" if frozen else "unresolved")
            )
            for name, head in heads.items():
                decisions = [selected(r, head, lookup) for r in items]
                match = all(t == r["pos"] for t, r in zip(decisions, items, strict=True))
                z = metrics[name]
                z.update(
                    n=1,
                    correct=int(match),
                    wins=int(match and not native),
                    losses=int(native and not match),
                    tokens=len(items),
                    changes=sum(t != r["neg"] for t, r in zip(decisions, items, strict=True)),
                )
                z[group] += int(match)
                z[group + "_n"] += 1
        result[task] = metrics
    sums = {}
    for name in heads:
        total = Counter()
        for stats in result.values():
            total.update(stats[name])
        assert total["n"] == len(updated["events"])
        assert (
            total["correct"]
            == total["acquired_n"] + total["kept_n"] + total["wins"] - total["losses"]
        )
        sums[name] = total
    return dict(heads=sums, by_task=result, constrained=count, maximum=peak)


def eligible(orders):
    assert len(orders) == 2
    counts = [r["heads"] for r in orders]

    def total(a, k="correct"):
        return sum(v[a][k] for v in counts)

    conditions = dict(
        prior=total("p") > total("g"),
        refit=total("p") > total("u"),
        soft=total("p") >= total("k"),
        each=all(v["p"]["correct"] >= v["g"]["correct"] for v in counts),
        recovered=all(v["p"]["wins"] >= 1 for v in counts),
        protects=total("p", "acquired") > total("u", "acquired"),
    )
    return dict(continue_run=all(conditions.values()), criteria=conditions)


def training():
    src = Path("trial280")
    assert (src / "exit1").read_text().strip() == "0"
    bank = scenes(Path("trial267"))
    tasks = sorted(bank)
    seq = ordering(tasks)
    assert seq == json.loads((src / "complete.json").read_text())["sequences"]
    rows = list(enumerate(v for g in bank.values() for v in g))
    assert len(rows) == 109 and len(tasks) == 23
    return tasks, seq, rows


def load(m, o, seq, tasks):
    path = Path("trial280") / "states" / f"{o}_S2_{tasks.index(seq[-1]):02d}.pt"
    m.put(torch.load(path, weights_only=True, map_location="cpu"))


def main():
    begin = time.time()
    root = Path(__file__).parent
    torch.set_num_threads(2)
    tasks, seqs, rows = training()
    m = Student()
    base = capture(m, rows)
    assert base["cost"]["conflicts"] == 65
    stats = Counter(base["cost"])
    orders = []
    for o, seq in enumerate(seqs):
        load(m, o, seq, tasks)
        new = capture(m, rows)
        assert new["cost"]["conflicts"] == [35, 46][o]
        stats.update(new["cost"])
        orders.append(diagnostics(base, new, tasks))
        write(
            root / "progress.json",
            dict(count=o + 1, last=str(o), seconds=round(time.time() - begin, 2)),
        )
        print("finished pass", o + 1, flush=True)
    report = eligible(orders)
    write(
        root / "complete.json",
        dict(count=2, orders=orders, gate=report, stats=stats, elapsed=time.time() - begin),
    )
