"""Two prespecified readout mechanisms for inspecting margin-limited imitation."""

from pathlib import Path
import sys, json
import torch
import torch.nn.functional as F
from fit import Rows, fit, marginal


def wider(records, device):
    if not records:
        return None
    d = Rows(records, device=device)
    gap = torch.tensor([r["gap"] for r in records], dtype=d.x.dtype, device=device)
    y = d.y.sign() * ((gap + 1.25) / 2).clamp_max(10.0)[:, None]
    return d.subset, fit(d.x, y, d.q).float()


def groups(records, order, device, weighted=True):
    # Same conditional feature at training and inference. No input task id.
    output = {}
    hist = [r for r in records if r["task"] in order]
    for native in sorted(set(r["neg"] for r in hist)):
        group = [r for r in hist if r["neg"] == native]
        if all(r["pos"] == r["neg"] for r in group):
            continue
        d = Rows(group, device=device)
        y = d.y.sign()
        q = d.q.clone()
        if weighted:
            val = torch.zeros_like(q)
            norm = torch.zeros_like(q)
            old = []
            for t in order:
                new = [j for j, r in enumerate(group) if r["task"] == t]
                if not new:
                    continue
                if old:
                    gain, mass = marginal(d.x[old], y[old], d.q[old], d.x[new], y[new], d.q[new])
                    val[old] += gain / d.q[new].sum()
                    norm[old] += mass / d.q[new].sum()
                old += new
            q = q * torch.where(
                d.edit, 3.0 ** ((val / (norm + 0.012)).clamp(-1.0, 1.0)), torch.ones_like(q)
            )
        w = fit(d.x, y, q)
        keep = [i for i, v in enumerate(d.subset) if v != native]
        # The negative coordinate estimates total pressure to change the draft.
        pair = w[:, keep] - w[:, d.subset.index(native), None]
        output[native] = ([d.subset[i] for i in keep], pair.float())
    return output


def install(model, state, constant=False):
    model.reset_patch()
    if not state:
        return
    # All conditional heads fuse into two dense operations on selected columns.
    pairs = [(k, pos) for k, (v, w) in state.items() for pos in v]
    native = torch.tensor([a for a, b in pairs], device="cuda")
    alt = torch.tensor([b for a, b in pairs], device="cuda")
    unique, remap = torch.unique(alt, sorted=True, return_inverse=True)
    mat = torch.cat([w for v, w in state.values()], dim=1)

    def hook(module, args, out):
        h = F.normalize(args[1].float(), dim=1)
        if constant:
            h = torch.ones_like(h[:, :1])
        top, ids = out.max(dim=1)
        gap = top[:, None].float() - out[:, alt].float()
        support = (h @ mat).clamp(0.0, 1.5)
        bonus = (support * (gap + 0.65)).clamp_max(22.0)
        move = torch.where((ids[:, None] == native[None, :]) & (support > 0.0), bonus, 0.0)
        # Each (native,alternative) pair occurs only once.
        by_token = torch.zeros((len(h), len(unique)), dtype=move.dtype, device=move.device)
        by_token.index_add_(1, remap, move)
        model.patch_stats.update(calls=1, positions=len(h))
        return out.index_add_(1, unique, by_token.to(out.dtype))

    model.installed = model.layer.register_forward_hook(hook)


def check(points, tasks):
    modes = ["R", "B", "C"]
    results = {}
    for style in ["pooled", "leave_out"]:
        counts = {k: 0 for k in modes}
        total = 0
        for held in [None] if style == "pooled" else tasks:
            seen = [r for r in points if r["task"] != held]
            evals = [
                r for r in points if r["pos"] != r["neg"] and (held is None or r["task"] == held)
            ]
            total += len(evals)
            d = Rows(seen, device="cpu")
            narrow = (d.subset, fit(d.x, d.y, d.q).float())
            high = wider(seen, "cpu")
            cond = groups(seen, tasks, "cpu", False)
            for r in evals:
                p, n = r["pos"], r["neg"]
                for k, (keys, w), cap in [("R", narrow, 3.0), ("B", high, 10.0)]:
                    v = (r["x"] @ w).clamp(-cap, cap)
                    get = lambda i: float(v[keys.index(i)]) if i in keys else 0.0
                    counts[k] += int(get(p) - get(n) > r["gap"])
                if n in cond:
                    keys, w = cond[n]
                    if p in keys:
                        a = float((r["x"] @ w)[keys.index(p)].clamp(0.0, 1.5))
                        counts["C"] += int(min(22.0, a * (r["gap"] + 0.65)) > r["gap"])
        results[style] = dict(pairs=total, **counts)
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = Path(sys.argv[1])
    data = torch.load(p / "data.pt", map_location="cpu", weights_only=True)
    result = check(data, sorted(set(r["task"] for r in data)))
    print(result)
    (p / "contrast.json").write_text(json.dumps(result))
