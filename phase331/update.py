"""Full-batch preference updates from two responses at a shared, unaided prefix.

Both directions use the same parent-balanced pairs. The reference log
probabilities and anchor distributions are measured once at the original
source adapter, before any change. The auxiliary optimizer is temporary.
"""
import json
import math
import time
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    import devices  # configure the neutral local worker before importing torch

import torch
from distill import divergence, nll, rows_from, start
from learn import Learner, MAX_KL, TEMP, publish

BETA = 5.0
LR = 1.e-4


def pairs_from(path):
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list):
        raise ValueError("expected a list of pairs")
    totals = Counter()
    out = []
    for record in rows:
        p, y, z, w, q = (record[k] for k in ("p", "y", "z", "w", "q"))
        if not (isinstance(q, str) and type(w) in (int, float) and math.isfinite(w)
                and w > 0 and y != z and all(isinstance(s, list) and s for s in (p, y, z))
                and len(p) + max(len(y), len(z)) <= 20480
                and all(type(t) is int and t >= 0 for seq in (p, y, z) for t in seq)):
            raise ValueError("invalid pair")
        out.append(dict(q=q, p=p, y=y, z=z, w=w))
        totals[q] += w
    for row in out:
        row["w"] = row["w"] / totals[row["q"]] / len(totals)
    return out


def identities(rows):
    """Allow opposite preferences, but no change of examples or their weights."""
    return Counter((r["q"], tuple(r["p"]), tuple(sorted((tuple(r["y"]), tuple(r["z"])))),
                    round(r["w"], 12)) for r in rows)


def reply(r, key):
    return dict(p=r["p"], y=r[key], w=1.)


def scores(model, rows):
    # distill.nll computes per-response mean NLL with a frozen vocabulary head.
    return [(-nll(model, [reply(r, "y")]), -nll(model, [reply(r, "z")])) for r in rows]


def objective(rows, ref, now):
    """Return stable logistic loss and coefficients multiplying NLL(y)-NLL(z)."""
    if not rows:
        return dict(loss=None, nll=None, other_nll=None, relative_margin=None), []
    coeff = []
    loss = chosen = other = margin = 0.
    for row, (a0, b0), (a, b) in zip(rows, ref, now, strict=True):
        w = row["w"]
        delta = (a-b) - (a0-b0)
        x = BETA * delta
        u = math.exp(-abs(x))
        loss += w * (max(0., -x) + math.log1p(u))
        coeff.append(w * BETA * (u if x >= 0. else 1.) / (1.+u))
        chosen -= w * a
        other -= w * b
        margin += w * delta
    return dict(loss=loss, nll=chosen, other_nll=other, relative_margin=margin), coeff


def fit(model, job, rows, anchors, steps):
    then = time.monotonic()
    gpu = model.device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    if rows and not anchors:
        raise ValueError("missing plain anchors")
    source = start(model, job["src"])
    params = source["params"]
    ref = scores(model, rows)
    initial = model.probe(anchors) if rows else []
    metrics, coeff = objective(rows, ref, ref)
    stats = dict(rows=len(rows), questions=len({r["q"] for r in rows}),
                 tokens=sum(len(r["y"])+len(r["z"]) for r in rows), anchors=len(anchors),
                 probe_tokens=sum(map(len, initial)), steps=steps, updates=0,
                 beta=BETA, lr=LR, temperature=TEMP, mean_kl=0., grad_norms=[],
                 kl_history=[], loss_history=[], rejected=False)
    stats.update({k+"_before": v for k, v in metrics.items()})
    if rows:
        opt = torch.optim.AdamW(model.params, lr=LR, weight_decay=0., foreach=False)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for r, w in zip(rows, coeff, strict=True):
                # Exact chain rule at current log probabilities; no graph is
                # retained between replies and neither prompt has a loss.
                model.backward_row(reply(r, "y"), "plain", w/len(r["y"]))
                model.backward_row(reply(r, "z"), "plain", -w/len(r["z"]))
            norm = float(torch.nn.utils.clip_grad_norm_(
                model.params, 1., error_if_nonfinite=True))
            stats["grad_norms"].append(norm)
            if norm == 0.:
                break
            opt.step()
            opt.zero_grad(set_to_none=True)
            kl = divergence(model, anchors, initial)
            stats["kl_history"].append(kl)
            if kl > MAX_KL:
                stats["rejected"] = True
                # No more auxiliary updates. Restore the last accepted state.
                model.reset(dict(params=params, optimizer=source["optimizer"]))
                break
            params = model.snapshot()
            if not all(torch.isfinite(v).all() for v in params.values()):
                raise FloatingPointError("nonfinite adapter state")
            metrics, coeff = objective(rows, ref, scores(model, rows))
            stats["loss_history"].append(metrics["loss"])
            stats["mean_kl"] = kl
            stats["updates"] += 1
    before = source["params"]
    stats.update({k+"_after": v for k, v in metrics.items()})
    stats.update(update=stats["updates"] > 0,
                 changed_tensors=sum(not torch.equal(p.bfloat16(), before[k].bfloat16())
                                     for k,p in params.items()),
                 change_norm=math.sqrt(sum(float((p-before[k]).square().sum())
                                           for k,p in params.items())),
                 reserved_mib=round(torch.cuda.max_memory_reserved()/1048576) if gpu else 0,
                 seconds=time.monotonic()-then)
    # All later ordinary RL steps inherit the original, unmodified RL momentum.
    publish(job, dict(params=params, optimizer=source["optimizer"]), stats)
    print("step", stats["rows"], stats["updates"], stats["mean_kl"],
          stats["changed_tensors"], flush=True)
    return stats


def main():
    from transformers import AutoModelForCausalLM
    request = json.loads(Path("request.json").read_text())
    jobs = request["jobs"]
    steps = request["steps"]
    if type(steps) is not int or steps != 4 or not jobs:
        raise ValueError("invalid steps or jobs")
    anchors = rows_from(request["anchors"])
    data = [pairs_from(job["data"]) for job in jobs]
    first = identities(data[0])
    if any(identities(rows) != first or not Path(job["src"]).samefile(jobs[0]["src"])
           for job, rows in zip(jobs, data, strict=True)):
        raise ValueError("unmatched comparisons")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected a single visible device")
    torch.cuda.set_per_process_memory_fraction(.30, 0)
    net = AutoModelForCausalLM.from_pretrained(
        "./model", local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda:0")
    if net.config.model_type != "qwen3" or net.config.hidden_size != 2560:
        raise ValueError("unexpected backbone")
    model = Learner(net)
    for job, rows in zip(jobs, data, strict=True):
        fit(model, job, rows, anchors, steps)


if __name__ == "__main__":
    main()
