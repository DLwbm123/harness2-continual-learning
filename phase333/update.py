"""Distill a frozen projected context at the student's own response prefixes.

The base supplies the teacher, anchor distributions and original RL state.
The possibly different source supplies only the current student weights.
"""
import json
import math
import time
from pathlib import Path

if __name__ == "__main__":
    import devices  # configure local worker paths before torch loads

import torch
from distill import divergence, rows_from, start
from learn import Learner, MAX_KL, TEMP, publish

LR = 1e-4


def samples(path):
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list):
        raise ValueError("expected a list of replies")
    rows = []
    for item in raw:
        q, p, m, y, w = (item[k] for k in ("q", "p", "m", "y", "w"))
        if not (isinstance(q, str) and type(w) in (int, float) and math.isfinite(w) and w > 0
                and all(isinstance(x, list) and x for x in (p, m, y))
                and all(type(t) is int and t >= 0 for x in (p, m, y) for t in x)
                and max(len(p), len(m)) + len(y) <= 20480):
            raise ValueError("invalid teaching record")
        rows.append(dict(q=q, p=p, m=m, y=y, w=w))
    total = math.fsum(r["w"] for r in rows)
    for r in rows:
        r["w"] /= total
    return rows


@torch.no_grad()
def teacher_cache(model, rows):
    # hidden() selects only positions predicting y.  Copy out the selected
    # vectors without retaining a whole prompt, attention cache or logits.
    return [model.hidden(r, "m").to("cpu", copy=True) for r in rows]


def objective(model, rows, cache, backward):
    """Weighted mean of per-reply token KL(teacher || student)."""
    total = torch.zeros((), dtype=torch.float32, device=model.device)
    with torch.set_grad_enabled(backward):
        for r, frozen in zip(rows, cache, strict=True):
            h = model.hidden(r, "p")
            n = len(r["y"])
            if len(h) != n or frozen.shape != h.shape:
                raise ValueError("unaligned reply prefixes")
            if backward:
                dh = torch.empty_like(h)
            for i in range(0, n, 64):
                sl = slice(i, i + 64)
                # The vocabulary head is shared and frozen. Only its input
                # hidden states depend on the differing adapter weights.
                with torch.no_grad():
                    teacher = model.logp(frozen[sl].to(model.device))
                leaf = h[sl].detach().requires_grad_(backward)
                block = (teacher.exp() * (teacher - model.logp(leaf))).sum() * (r["w"]/n)
                total.add_(block.detach())
                if backward:
                    dh[sl] = torch.autograd.grad(block, leaf)[0]
            if backward:
                h.backward(dh)
    value = float(total)
    if not math.isfinite(value) or value < -1e-4:
        raise FloatingPointError("invalid teaching KL")
    return max(value, 0.)


def fit(model, job):
    then = time.monotonic()
    if job["steps"] != 4 or type(job["steps"]) is not int:
        raise ValueError("expected four full-batch steps")
    rows = samples(job["data"])
    anchors = rows_from(job["anchors"])
    if len(anchors) != 16:
        raise ValueError("expected sixteen fixed plain anchors")
    if any(p.requires_grad for p in model.net.lm_head.parameters()):
        raise ValueError("vocabulary head must remain frozen")
    gpu = model.device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    base = start(model, job["base"])
    initial = model.probe(anchors)
    cache = teacher_cache(model, rows)
    src = start(model, job["src"])
    before = params = src["params"]
    prior_kl = divergence(model, anchors, initial)
    if prior_kl > MAX_KL:
        raise ValueError("source exceeds the fixed base policy KL limit")
    stats = dict(rows=len(rows), questions=len({r["q"] for r in rows}),
                 tokens=sum(len(r["y"]) for r in rows), anchors=len(anchors),
                 probe_tokens=sum(map(len, initial)), steps=job["steps"], updates=0,
                 grad_norms=[], kl_history=[], rejected=False, mean_kl=prior_kl,
                 kl_before=prior_kl, temperature=TEMP, lr=LR,
                 loss_before=None, loss_after=None)
    if rows:
        opt = torch.optim.AdamW(model.params, lr=LR, weight_decay=0., foreach=False)
        for step in range(job["steps"]):
            opt.zero_grad(set_to_none=True)
            current = objective(model, rows, cache, True)
            if step == 0:
                stats["loss_before"] = current
            stats["loss_after"] = current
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
                model.reset(dict(params=params, optimizer=base["optimizer"]))
                break
            params = model.snapshot()
            if not all(torch.isfinite(v).all() for v in params.values()):
                raise FloatingPointError("nonfinite adapter")
            stats["updates"] += 1
            stats["mean_kl"] = kl
        else:
            stats["loss_after"] = objective(model, rows, cache, False)
    stats.update(update=stats["updates"] > 0,
                 changed_tensors=sum(not torch.equal(v.bfloat16(), before[k].bfloat16())
                                     for k,v in params.items()),
                 change_norm=math.sqrt(sum(float((v-before[k]).square().sum())
                                           for k,v in params.items())),
                 reserved_mib=round(torch.cuda.max_memory_reserved()/1048576) if gpu else 0,
                 seconds=time.monotonic()-then)
    publish(job, dict(params=params, optimizer=base["optimizer"]), stats)
    print("step", stats["rows"], stats["updates"], stats["mean_kl"],
          stats["changed_tensors"], flush=True)
    return stats


def main():
    from transformers import AutoModelForCausalLM
    job = json.loads(Path("request.json").read_text())
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected one visible device")
    torch.cuda.set_per_process_memory_fraction(.30, 0)
    net = AutoModelForCausalLM.from_pretrained(
        "./model", local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda:0")
    if net.config.model_type != "qwen3" or net.config.hidden_size != 2560:
        raise ValueError("unexpected backbone")
    fit(Learner(net), job)


if __name__ == "__main__":
    main()
