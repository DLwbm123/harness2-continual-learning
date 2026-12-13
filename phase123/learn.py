"""Sequential candidate admission on one GPU. Only unlabelled delayed evidence is read."""
import importlib.util
import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = (ROOT / "phase120").is_dir()
source = ROOT / ("phase120/learn.py" if LOCAL else "trial121/experiment.py")
if LOCAL:
    sys.path.insert(0, str(ROOT / "phase114"))
spec = importlib.util.spec_from_file_location("paired", source)
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)
from packets import load_packets
from schedule import ARMS, SCORED, choose, orders, random_masks, top


def event(probe, w, check):
    """Mean event score for each column. No unobserved positions are scored."""
    pred = (probe.p.x @ w).cpu().numpy()
    v = np.pad(pred.clip(0., 1.), ((0, 1), (0, 0)))[probe.index]
    cdf = 1. - np.cumprod(1. - v, axis=1)
    mask = probe.call | probe.request
    count = probe.case.T @ mask.sum(1)
    loss = (cdf - probe.call[:, :, None])**2
    scores = -((probe.case.T @ (loss * mask[:, :, None]).sum(1)) / count[:, None]).mean(0)
    assert np.isfinite(scores).all()
    if check:
        assert np.allclose(probe.score(pred)[0], scores, atol=1.e-12, rtol=0.)
    return scores[1:] - scores[0]


def flow(tasks, order, group, index):
    t = [tasks[i] for i in order]
    m = len(ARMS)
    test = torch.cat([a[3] for a in t])
    bounds = np.cumsum([0] + [len(a[3]) for a in t])
    draws = random_masks(group, index)
    check = index == 0
    max_error = 0.
    decisions = np.zeros((m,5,24), dtype=bool)
    # Rows are the three counterfactual update depths, columns the three probes.
    scores = np.zeros((len(SCORED),5,3,3,24), dtype=np.float64)
    local = np.zeros((5,24))
    post, final, stopped = [], [], []
    checks = []
    # Histories are tuples of admitted row IDs, one entry per matured source.
    def data(k, hist):
        assert 0 <= k <= 7 and len(hist) <= max(k-2, 0)
        return [t[j][0] for j in range(k+1)] + [t[j][1][i] for j, ids in enumerate(hist) for i in ids]

    @lru_cache(None)
    def state(k, hist):
        return paired.plain(torch.cat(data(k, hist)))

    @lru_cache(None)
    def contrast(s, k, hist, current):
        # k is a committed historical checkpoint or the pre-admission checkpoint.
        assert len(hist) <= s and s <= k <= s+3
        f = paired.Fits(data(k, hist), t[s][1])
        w = f.single()
        if check:
            ref = paired.plain(torch.cat(data(k, hist) + [t[s][1][0]]))
            checks.append(float((w[:,1:2] - ref).abs().max().item()))
        if current:
            assert s == k
            return event(t[s][2], w, check)
        # All three probes are available only at the decision time s+3.
        return np.stack([event(t[j][2], w, check) for j in range(s+1, s+4)])

    persist = None
    admission = []
    for a, name in enumerate(ARMS):
        hist = ()
        log = []
        predictions = []
        for k in range(8):
            if k >= 3:
                s = k-3
                assert len(hist) == s
                if name in SCORED:
                    segment = np.stack([contrast(s, r, log[r] if r < k else hist, False)
                                        for r in (s+1, s+2, k)])
                    scores[SCORED.index(name), s] = segment
                    mask = choose(name, segment)
                elif name == "immediate":
                    local[s] = contrast(s, s, log[s], True)
                    mask = top(local[s])
                elif name.startswith("draw"):
                    mask = draws[s, int(name[-1])]
                else:
                    assert name in ("skip","all")
                    mask = np.full(24, name == "all", dtype=bool)
                decisions[a, s] = mask
                if name == "persist":
                    admission.append(hist)
                hist += (tuple(np.flatnonzero(mask).tolist()),)
            log.append(hist)
            # The only output used here from the fixed test split is a binary prediction.
            predictions.append((t[k][3] @ state(k,hist))[:,0] >= .5)
        assert len(hist) == 5
        if name == "persist":
            persist = hist
        post.append(torch.cat(predictions))
        final.append((test @ state(7,hist))[:,0] >= .5)
        # Stop accepting candidates after the 6th service. Keep the last two common updates.
        stopped.append((test[bounds[6]:] @ state(7,log[5]))[:,0] >= .5)

    def pack(parts):
        return np.packbits(torch.stack(parts).cpu().numpy(), axis=-1, bitorder="little")

    # Conditional attribution only, once every policy has finished. Future choices
    # stay fixed. Never use this contrast to improve or select a candidate.
    paired_hits = []
    for s in range(5):
        assert admission[s] == persist[:s]
        masks = np.stack([decisions[0,s], top(np.diagonal(scores[0,s], axis1=0,axis2=1).mean(-1))])
        blocks = []
        for k, hist in ((s+3,admission[s]), (7,persist[:s] + ((),) + persist[s+1:])):
            f = paired.Fits(data(k, hist), t[s][1])
            w = torch.cat([f.single(), f.columns(masks)], dim=1)
            direct = state(k, persist[:s+1] if len(hist) == s else persist)
            checks.append(float((w[:,25:26] - direct).abs().max().item()))
            blocks.append((test @ w).T >= .5)
        paired_hits.append(torch.stack(blocks))
    max_error = max(checks)
    assert max_error < 1.e-8
    flags = np.stack([a.sum(1) for a in decisions])
    assert np.all(flags[:6] == 6) and np.all(flags[-2] == 0) and np.all(flags[-1] == 24)
    assert np.isfinite(scores).all() and np.isfinite(local).all()
    activities = [state.cache_info().misses, contrast.cache_info().misses]
    state.cache_clear()
    contrast.cache_clear()
    return (dict(order=order, masks=decisions, scores=scores, local=local,
                 post=pack(post), final=pack(final), stopped=pack(stopped), bound=bounds,
                 paired=pack(paired_hits)), max_error, activities)


@torch.no_grad()
def main():
    assert torch.cuda.device_count() == 1 and not (HERE/"complete.json").exists()
    assert not any((HERE/k).exists() for k in ("local_ids.json","answers.json","reference.json","labels.json"))
    src = ROOT / "trial123"
    assert (src/"exit1").read_text().strip() == "0"
    tick = time.monotonic()
    cohorts = load_packets(src, "cuda", paired)
    info = dict(device=torch.cuda.get_device_name(), arms=ARMS, scored=SCORED, parts=[],
                max_diff=0., events=[], solves=0, contrasts=0)
    for c, tasks in enumerate(cohorts):
        info["events"].append([[int(t[2].call.sum()), int(t[2].request.sum())] for t in tasks])
        np.savez_compressed(HERE/f"positions{c}.npz", pos=np.concatenate([t[4] for t in tasks]))
        for j, order in enumerate(orders()):
            data, error, calls = flow(tasks, order, c, j)
            info["max_diff"] = max(info["max_diff"], error)
            path = HERE/f"p{c}_{j:02d}.npz"
            np.savez_compressed(path, **data)
            info["solves"] += calls[0]
            info["contrasts"] += calls[1]
            info["parts"].append(path.name)
            if not j or (j+1)%4 == 0:
                print("sealed", c, j+1, "of 64", round(time.monotonic()-tick, 2), flush=True)
    info.update(seconds=time.monotonic()-tick, peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    main()
