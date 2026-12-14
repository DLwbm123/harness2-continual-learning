"""Separate estimates of retention and adaptation for sequential admission. Only unlabelled delayed evidence is read."""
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
from schedule import ARMS, ESTIMATE, REFERENCE, values, previous, orders, random_masks, top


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
    test = torch.cat([a[3] for a in t])
    bounds = np.cumsum([0] + [len(a[3]) for a in t])
    draws = random_masks(group % 2, index)
    check = index == 0
    decisions = np.zeros((len(ARMS),5,24), dtype=bool)
    old = np.zeros((4,5,5,24))
    change = np.zeros((4,5,2,3,24))
    previous_grid = np.zeros((2,5,3,3,24))
    local = np.zeros((5,24))
    post, final, stopped = [], [], []
    checks = []

    def data(k, hist):
        assert 0 <= k <= 7 and len(hist) <= max(k-2, 0)
        return [t[j][0] for j in range(k+1)] + [t[j][1][i] for j, ids in enumerate(hist) for i in ids]

    @lru_cache(None)
    def state(k, hist):
        return paired.plain(torch.cat(data(k, hist)))

    @lru_cache(None)
    def single(s, k, hist):
        assert len(hist) <= s and s <= k <= s+3
        training = data(k,hist)
        w = paired.Fits(training, t[s][1]).single()
        if check:
            ref = paired.plain(torch.cat(training + [t[s][1][0]]))
            checks.append(float((w[:,1:2]-ref).abs().max().item()))
        return w

    @lru_cache(None)
    def score(s, k, hist, probe):
        return event(t[probe][2], single(s,k,hist), check)

    chosen = None
    for a, name in enumerate(ARMS):
        hist = ()
        log, prediction = [], []
        for k in range(8):
            if k >= 3:
                s = k-3
                assert len(hist) == s
                if name in ESTIMATE:
                    # Each branch has its own history. Hold this history fixed
                    # across the two sides of a candidate intervention.
                    old[a,s,:s+1] = np.stack([score(s,k,hist,j) for j in range(s+1)])
                    for i,j in enumerate(range(s+1,k+1)):
                        # Only j's eight anchors change between these snapshots.
                        # Do not include another source admitted at the end of j.
                        pre = log[j-1]
                        change[a,s,0,i] = score(s,j-1,pre,j)
                        change[a,s,1,i] = score(s,j,pre,j)
                    metric = values(old[a,s,:s+1],change[a,s])
                    mask = top(metric[name])
                elif name in REFERENCE:
                    g = np.stack([[score(s,r,log[r] if r < k else hist,j)
                                   for j in range(s+1,k+1)] for r in range(s+1,k+1)])
                    previous_grid[REFERENCE.index(name),s] = g
                    mask = previous(name,g)
                elif name == "immediate":
                    local[s] = score(s,s,log[s],s)
                    mask = top(local[s])
                elif name.startswith("draw"):
                    mask = draws[s,int(name[-1])]
                else:
                    assert name in ("skip","all")
                    mask = np.full(24,name=="all",dtype=bool)
                decisions[a,s] = mask
                hist += (tuple(np.flatnonzero(mask).tolist()),)
            log.append(hist)
            prediction.append((t[k][3] @ state(k,hist))[:,0] >= .5)
        assert len(hist) == 5
        if name == "joint":
            chosen = hist
        post.append(torch.cat(prediction))
        final.append((test @ state(7,hist))[:,0] >= .5)
        stopped.append((test[bounds[6]:] @ state(7,log[5]))[:,0] >= .5)

    def pack(batch):
        return np.packbits(torch.stack(batch).cpu().numpy(),axis=-1,bitorder="little")

    # All decisions are now fixed. These predictions never enter any policy.
    # Columns 0, 1..24 and 25..27: skip, single, joint/R/P on the joint history.
    at_end, novel = [], []
    for s in range(5):
        v = values(old[0,s,:s+1], change[0,s])
        masks = np.stack([top(v[name]) for name in ESTIMATE[:3]])
        assert np.array_equal(masks[0],decisions[0,s])

        def variants(k,hist):
            f = paired.Fits(data(k,hist),t[s][1])
            w = torch.cat([f.single(), f.columns(masks)],dim=1)
            direct = state(k, chosen if len(hist)==5 else chosen[:s+1])
            checks.append(float((w[:,25:26]-direct).abs().max().item()))
            return w

        # Retention at the end, holding every later choice constant.
        w = variants(7,chosen[:s]+((),)+chosen[s+1:])
        at_end.append((test @ w).T >= .5)
        if s < 4:
            # A task that could not have influenced the scores or the choice.
            # Compare before vs after only its common anchors, with the same e.
            x = t[s+4][3]
            novel.append(torch.stack([(x @ variants(k,chosen[:s])).T >= .5
                                      for k in (s+3,s+4)]))
    assert np.all(decisions[:-2].sum(-1)==6)
    assert not decisions[-2].any() and decisions[-1].all()
    assert all(np.isfinite(v).all() for v in [old,change,previous_grid,local])
    assert max(checks) < 1.e-8
    calls = [c.cache_info().misses for c in (state,single,score)]
    for c in (state,single,score):
        c.cache_clear()
    return (dict(order=order,masks=decisions,old=old,change=change,grid=previous_grid,
                 local=local,post=pack(post),final=pack(final),stopped=pack(stopped),bound=bounds,
                 at_end=pack(at_end),novel=pack([torch.cat(novel,dim=-1)]).squeeze(0)),max(checks),calls)


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and not (HERE/"complete.json").exists()
    assert not any((HERE/k).exists() for k in ("local_ids.json","answers.json","reference.json","labels.json"))
    tick = time.monotonic()
    meta = dict(device=torch.cuda.get_device_name(), arms=ARMS, parts=[], max_diff=0.,
                calls=[0,0,0],events=[], times=[])
    for pool, (src,n) in enumerate([(ROOT/"trial125",32),(ROOT/"trial123",48)]):
        assert (src/"exit1").read_text().strip()=="0"
        for sub,tasks in enumerate(load_packets(src,"cuda",paired,n)):
            c = 2*pool+sub
            meta["events"].append([[int(t[2].call.sum()),int(t[2].request.sum())] for t in tasks])
            np.savez_compressed(HERE/f"positions{c}.npz",pos=np.concatenate([t[4] for t in tasks]))
            for j,order in enumerate(orders()):
                path = HERE/f"p{c}_{j:02d}.npz"
                output,error,calls = flow(tasks,order,c,j)
                meta["max_diff"] = max(meta["max_diff"],error)
                meta["calls"] = [a+b for a,b in zip(meta["calls"],calls)]
                np.savez_compressed(path,**output)
                meta["parts"].append(path.name)
                if j==0 or (j+1)%8==0:
                    print("sealed",c,j+1,"of 64",round(time.monotonic()-tick,2),flush=True)
            meta["times"].append(time.monotonic()-tick)
    meta.update(seconds=time.monotonic()-tick, peak=torch.cuda.max_memory_allocated())
    (HERE/"complete.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    main()
