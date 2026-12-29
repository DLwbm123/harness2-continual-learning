"""Fit an adapter to pre-filtered public search evidence, without the advice.

The caller verifies the public receipts and sets parent-balanced weights.
No episode outcome is needed here.  Input rows contain a plain prompt p
and the model's own aligned reply y through the command, never simulator
output as a target.  The optimizer starts cold for each independent job.
"""
import copy
import json
import math
import time
from pathlib import Path

if __name__ == "__main__":
    import devices  # configure local worker paths before importing torch

import torch
from safetensors.torch import load_file
from learn import Learner, MAX_KL, RATE, TEMP, publish


def rows_from(path):
    records = json.loads(Path(path).read_text())
    if not isinstance(records, list):
        raise ValueError("expected a list of training rows")
    result = []
    for row in records:
        p, y, w, q = row["p"], row["y"], row["w"], row["q"]
        if not (isinstance(q, str) and isinstance(p, list) and isinstance(y, list)
                and p and y and len(p) + len(y) <= 20480
                and all(type(tok) is int and tok >= 0 for seq in (p, y) for tok in seq)
                and type(w) in (float, int) and math.isfinite(w) and w > 0):
            raise ValueError("invalid training row")
        result.append(dict(q=q, p=p, y=y, w=w))
    total = math.fsum(row["w"] for row in result)
    for row in result:
        row["w"] /= total
    return result


@torch.no_grad()
def start(model, src):
    """Restore full-precision parameters, checking their deployed BF16 form."""
    src = Path(src)
    source = torch.load(src/"state.pt", weights_only=True, map_location="cpu")
    saved = load_file(str(src/"adapter_model.safetensors"))
    params = source["params"]
    if params.keys() != model.weights.keys() or saved.keys() != params.keys():
        raise ValueError("incompatible adapter")
    for name, param in model.weights.items():
        val = params[name]
        if (val.shape != param.shape or not torch.isfinite(val).all()
                or not torch.equal(saved[name], val.bfloat16())):
            raise ValueError("inconsistent adapter state")
        param.copy_(val)
    model.net.zero_grad(set_to_none=True)
    return source


@torch.no_grad()
def nll(model, rows):
    """Weighted mean of per-reply mean negative log-probabilities in nats."""
    if not rows:
        return None
    loss = torch.zeros((), dtype=torch.float32, device=model.device)
    for row in rows:
        h = model.hidden(row, "p")
        y = torch.tensor(row["y"], device=model.device)
        for i in range(0, len(y), 64):
            sl = slice(i, i + 64)
            selected = model.logp(h[sl]).gather(1, y[sl, None])
            loss.sub_(selected.sum(), alpha=row["w"] / len(y))
    value = float(loss)
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite teaching loss")
    return value


@torch.no_grad()
def divergence(model, anchors, initial):
    """KL(initial || proposed) on the same plain prefixes at every step."""
    numerator = 0.
    count = 0
    for row, old in zip(anchors, initial, strict=True):
        new, = model.probe([row])
        numerator += float((old.exp() * (old - new)).sum())
        count += len(old)
    mean = numerator / count
    if not math.isfinite(mean) or mean < -1e-4:
        raise FloatingPointError("invalid anchor KL")
    return max(mean, 0.)


def fit(model, job, anchors, steps):
    begin = time.monotonic()
    gpu = model.device.type == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    source = start(model, job["src"])
    rows = rows_from(job["data"])
    if rows and not anchors:
        raise ValueError("cannot train without fixed plain anchors")
    stats = dict(rows=len(rows), questions=len({r["q"] for r in rows}),
                 tokens=sum(len(r["y"]) for r in rows), anchors=len(anchors),
                 steps=steps, updates=0, grad_norms=[], kl_history=[],
                 rejected=False, mean_kl=0., temperature=TEMP, nll_before=nll(model, rows))
    reference = model.probe(anchors) if rows else []
    stats["probe_tokens"] = sum(map(len, reference))
    state = source
    if rows:
        opt = torch.optim.AdamW(model.params, lr=RATE, weight_decay=0., foreach=False)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            for row in rows:
                model.backward_row(row, "plain", row["w"] / len(row["y"]))
            norm = torch.nn.utils.clip_grad_norm_(model.params, 1., error_if_nonfinite=True)
            stats["grad_norms"].append(float(norm))
            if not norm:
                break
            opt.step()
            opt.zero_grad(set_to_none=True)
            kl = divergence(model, anchors, reference)
            stats["kl_history"].append(kl)
            if kl > MAX_KL:
                # Restore both parameter and optimizer snapshots. There is no
                # further update after rejection, including a reduced step.
                model.reset(state)
                stats["rejected"] = True
                break
            params = model.snapshot()
            if not all(torch.isfinite(p).all() for p in params.values()):
                raise FloatingPointError("nonfinite adapter")
            state = dict(params=params, optimizer=copy.deepcopy(opt.state_dict()))
            stats["updates"] += 1
            stats["mean_kl"] = kl
    before = source["params"]
    after = state["params"]
    stats.update(
        update=stats["updates"] > 0,
        nll_after=nll(model, rows) if stats["updates"] else stats["nll_before"],
        changed_tensors=sum(not torch.equal(v.bfloat16(), before[k].bfloat16())
                            for k, v in after.items()),
        change_norm=math.sqrt(sum(float((v - before[k]).square().sum())
                                  for k, v in after.items())),
        reserved_mib=round(torch.cuda.max_memory_reserved()/1048576) if gpu else 0,
        seconds=time.monotonic()-begin,
    )
    # Keep the common RL optimizer unchanged across branches. The
    # independent teacher optimizer is not carried into the next task.
    publish(job, dict(params=state["params"], optimizer=source["optimizer"]), stats)
    print("step", stats["rows"], stats["updates"], stats["mean_kl"],
          stats["changed_tensors"], flush=True)
    return stats


def main():
    from transformers import AutoModelForCausalLM
    request = json.loads(Path("request.json").read_text())
    steps = request["steps"]
    if not (type(steps) is int and steps > 0 and request["jobs"]):
        raise ValueError("invalid step or job count")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected a single visible device")
    torch.cuda.set_per_process_memory_fraction(.30, 0)
    net = AutoModelForCausalLM.from_pretrained(
        "./model", local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda:0")
    if net.config.model_type != "qwen3" or net.config.hidden_size != 2560:
        raise ValueError("unexpected backbone")
    learner = Learner(net)
    anchors = rows_from(request["anchors"])
    for job in request["jobs"]:
        fit(learner, job, anchors, steps)


if __name__ == "__main__":
    main()
