"""Serial low-rank updates with matched old-example indices. Save adapters only."""

from pathlib import Path
import torch, json, time, random
from collections import defaultdict
from attention import Student
from records import scenes
from fit import Rows, marginal
from sequence import ordering


def link():
    records = scenes(Path("trial267"))
    rows = [e for batch in records.values() for e in batch]
    events = torch.load("trial269/data.pt", map_location="cpu", weights_only=True)
    j = -1
    for r in events:
        if r["position"] == 0:
            j += 1
        assert (r["task"], r["shot"]) == (rows[j]["task"], rows[j]["shot"])
        r["index"] = j
    assert j + 1 == len(rows) == 109
    return rows, events, sorted(records)


def credit(events, scope, shot):
    notes = defaultdict(list)
    seen = [
        r for r in events if r["task"] in scope and (r["task"] != scope[-1] or r["shot"] <= shot)
    ]
    for native in sorted(set(r["neg"] for r in seen)):
        g = [r for r in seen if r["neg"] == native]
        if len(set(r["task"] for r in g)) < 2 or all(r["pos"] == native for r in g):
            continue
        d = Rows(g, device="cpu")
        val = torch.zeros_like(d.q)
        mass = torch.zeros_like(d.q)
        old = []
        targets = d.y.sign()
        for task in scope:
            new = [i for i, r in enumerate(g) if r["task"] == task]
            if not new:
                continue
            if old:
                gain, scale = marginal(
                    d.x[old], targets[old], d.q[old], d.x[new], targets[new], d.q[new]
                )
                val[old] += gain / d.q[new].sum()
                mass[old] += scale / d.q[new].sum()
            old += new
        for i, r in enumerate(g):
            if d.edit[i] and r["task"] != scope[-1]:
                notes[r["index"]].append(float(val[i] / (mass[i] + 0.012)))
    return {i: 3.0 ** min(1.0, max(-1.0, sum(v) / len(v))) for i, v in notes.items()}


def steps(rows, events, seq, t, s, mode):
    k = seq[t]
    here = [i for i, r in enumerate(rows) if r["task"] == k and r["shot"] == s]
    old = [i for i, r in enumerate(rows) if r["task"] in seq[:t]]
    rng = random.Random(f"262/{k}/{s}")
    shuffled = here.copy()
    rng.shuffle(shuffled)
    pair = [rng.choice(old) for i in here] if old and mode in ("R", "D") else shuffled
    weights = credit(events, seq[: t + 1], s) if mode == "D" and old and here else {}
    return [(i, j, weights.get(j, 1.0)) for i, j in zip(here, pair, strict=True)]


def main():
    p = Path(__file__).parent
    root = p / "states"
    root.mkdir()
    start = time.time()
    rows, events, tasks = link()
    seqs = ordering(tasks)
    torch.set_num_threads(2)
    m = Student(stable=json.loads((p / "setup.json").read_text()).get("stable", False))
    deviations = []
    for e in events:
        ids = m.tok.encode(rows[e["index"]]["label"], add_special_tokens=False)
        assert ids[e["position"]] == e["pos"]
    results = {}
    prefix_states = {}
    final = {}
    for order, mode in [(2, "I")] + [(o, a) for o in (0, 1) for a in "SRD"]:
        seq = tasks if order == 2 else seqs[order]
        if mode != "I":
            m.reset()
        trace = []
        for t, k in enumerate(seq):
            if mode == "I":
                m.reset()
            for s in [0, 1]:
                if mode == "D":
                    control = steps(rows, events, seq, t, s, "R")
                update = steps(rows, events, seq, t, s, mode)
                if mode == "D":
                    assert [(i, j) for i, j, w in update] == [(i, j) for i, j, w in control]
                for i, j, w in update:
                    loss, norm = m.step(rows[i], rows[j], w)
                    trace.append((loss, norm, w))
                if mode in ("I", "D") or s == 1:
                    key = f"{order}_{mode}{s + 1}_{tasks.index(k):02d}"
                    state = m.get()
                    assert all(torch.isfinite(a).all() for a in state)
                    torch.save(state, root / (key + ".pt"))
                    if t == 0 and s == 1 and mode != "I":
                        if order not in prefix_states:
                            prefix_states[order] = state
                        else:
                            discrepancy = max(
                                float((a - b).abs().max())
                                for a, b in zip(prefix_states[order], state)
                            )
                            deviations.append(discrepancy)
                            assert discrepancy < 0.0001, discrepancy
            if t % 4 == 0 or t + 1 == len(seq):
                print(
                    "training",
                    order,
                    mode,
                    t + 1,
                    len(trace),
                    round(time.time() - start, 1),
                    flush=True,
                )
            (p / "progress.json").write_text(
                json.dumps(dict(order=order, arm=mode, task=t + 1, steps=len(trace)))
            )
        assert len(trace) == 109
        key = f"{order}_{mode}"
        changed = sum(abs(w - 1) > 0.05 for a, b, w in trace)
        results[key] = dict(
            steps=len(trace),
            mean_loss=sum(a for a, b, w in trace) / len(trace),
            max_norm=max(b for a, b, w in trace),
            weighted=changed,
        )
        if mode != "I":
            assert any(not torch.equal(a, b) for a, b in zip(m.get(), m.initial))
            final[key] = m.get()
    assert len(list(root.glob("*.pt"))) == 230
    m.put()
    fits = {"base": m.check_fit(rows)}
    for k, state in final.items():
        m.put(state)
        fits[k] = m.check_fit(rows)
    print("fitting", fits, flush=True)
    report = dict(
        sequences=seqs,
        summary=results,
        fits=fits,
        first_max=deviations,
        elapsed=time.time() - start,
        parameters=sum(r.numel() for r in m.params),
        peak=int(torch.cuda.max_memory_allocated()),
    )
    (p / "complete.json").write_text(json.dumps(report))
