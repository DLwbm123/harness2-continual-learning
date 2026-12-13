"""Paired credit assignment on one GPU, with only the raw follow-up signal.
The 24 single edits share an identical 8-example-per-task history. A joint
write is refit from its own rows. Only unlabelled probes choose the rows.
"""
from pathlib import Path
import json
import random
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "trial115"))
from observations import DialogPacket, sigmoid, tensor

GROUP = ("delay", "immediate", "draw0", "draw1", "draw2", "draw3", "all", "gate")
SCORERS = ("events", "first", "call")
RIDGE = .01


def load_packets(folder, device):
    info = json.loads((folder / "complete.json").read_text())
    with np.load(folder / "index.npz", allow_pickle=False) as f:
        rows = f["rows"]
    data = [[], [], []]
    for meta in info["parts"]:
        k, i = meta["k"], meta["i"]
        with np.load(folder / f"part{k}_{i:05d}.npz", allow_pickle=False) as f:
            assert json.loads(str(f["meta"])) == meta
            data[k].append([f["margin"], f["yes"]] + ([f["x"]] if k == 0 else []))
    (short, y, x), (long, z), (ask, _) = ([np.concatenate(c) for c in zip(*v, strict=True)]
                                        for v in data)
    assert len(x) == len(long) == len(rows) and len(ask) == (rows[:, 6] >= 0).sum()
    assert np.isfinite(x).all() and np.allclose((x*x).sum(1), 1., atol=.0001)
    assert all(np.isfinite(m).all() for m in (short, long, ask))
    groups = []
    for r in range(2):
        tasks = []
        for j in range(9):
            parts = []
            for lo, hi in ((0, 32), (32, 48), (48, 96)):
                idx = np.flatnonzero((rows[:, 0] == r) & (rows[:, 1] == j) &
                                     (rows[:, 2] >= lo) & (rows[:, 2] < hi))
                a = DialogPacket(idx, rows, x, short, y, long, z, ask, device)
                assert a.n == hi-lo
                parts.append(a)
            support, probe, test = parts
            # Each support target and hazard depends on its own complete dialogue only.
            w = torch.sqrt(support.risk[:, None])
            features = torch.cat((w * support.x, w * support.targets), dim=1)
            chunks = [features[support.cases == i] for i in range(32)]
            assert all(len(c) > 0 for c in chunks)
            anchor = torch.cat(chunks[:8])
            tasks.append((anchor, chunks[8:], Evidence(probe, rows[probe.ids], ask),
                          test.x, rows[test.ids, :5]))
        groups.append(tasks)
    return groups


class Evidence:
    """Construct a mask of observable consequences for the logged trajectory."""
    def __init__(self, p, rows, ask):
        self.p = p
        # Column of a field at one turn, or an index of the zero pad.
        self.index = np.full((len(p.links), 8), len(p.ids), dtype=int)
        self.index[p.back, p.turn] = np.arange(len(p.ids))
        self.last = (self.index < len(p.ids)).sum(1) - 1
        assert (self.last >= 0).all()
        self.call = np.zeros_like(self.index, dtype=bool)
        self.call[np.arange(len(self.last)), self.last] = True
        self.request = np.zeros_like(self.call)
        # The assistant question prior to turn t supplies evidence about t-1.
        m = rows[:, 6] >= 0
        assert np.array_equal(m, p.turn > 0)
        q = np.flatnonzero(m)
        q = q[sigmoid(ask[rows[q, 6]]) >= .8]
        self.request[p.back[q], p.turn[q] - 1] = True
        assert not (self.call & self.request).any()
        self.case = np.eye(p.n)[p.case_for_field]

    def score(self, pred):
        # pred has one column per branch. Tests never have this class.
        assert len(pred) == len(self.p.ids) and np.isfinite(pred).all()
        v = np.pad(pred.clip(0., 1.), ((0, 1), (0, 0)))[self.index]
        cdf = 1. - np.cumprod(1. - v, axis=1)
        loss = (cdf - self.call[:, :, None])**2

        def event(mask):
            count = self.case.T @ mask.sum(1)
            assert count.min() >= 1
            return -((self.case.T @ (loss * mask[:, :, None]).sum(1)) / count[:, None]).mean(0)
        first = np.array([self.p.feedback(x >= .5).mean() for x in pred.T])
        return np.stack([event(self.call | self.request), first, event(self.call)])


def inverse_solution(a, b):
    return torch.cholesky_solve(b, torch.linalg.cholesky(a))


def plain(xy):
    x = xy[:, :-1]
    g = x @ x.T
    g.diagonal().add_(RIDGE)
    return x.T @ inverse_solution(g, xy[:, -1:])


class Fits:
    """Exact block update for weighted ridge. No heuristic extrapolation."""
    def __init__(self, shared, candidates):
        x = torch.cat(shared)
        z = torch.cat(candidates)
        y, v = x[:, -1:], z[:, -1:]
        x, z = x[:, :-1], z[:, :-1]
        xx = x @ x.T
        xx.diagonal().add_(RIDGE)
        t = x.T @ inverse_solution(xx, torch.cat((y, x @ z.T), dim=1))
        self.skip = t[:, :1]
        self.project = (z.T - t[:, 1:]) / RIDGE
        self.gram = z @ self.project
        self.gram = (self.gram + self.gram.T) * .5
        self.error = v - z @ self.skip
        offsets = np.cumsum([0] + [len(c) for c in candidates])
        self.groups = [np.arange(i, j) for i, j in zip(offsets[:-1], offsets[1:])]

    def columns(self, masks):
        ids = [np.concatenate([self.groups[i] for i in np.flatnonzero(m)])
               if m.any() else np.empty(0, dtype=int) for m in masks]
        n = max(1, max(map(len, ids)))
        valid = np.arange(n)[None, :] < np.array([len(v) for v in ids])[:, None]
        idx = torch.as_tensor(np.stack([np.pad(v, (0, n-len(v))) for v in ids]),
                              dtype=torch.long, device=self.gram.device)
        good = torch.as_tensor(valid, device=idx.device)
        g = self.gram[idx[:, :, None], idx[:, None, :]] * (good[:, :, None] & good[:, None, :])
        g.diagonal(dim1=1, dim2=2).add_(1.)
        coeff = inverse_solution(g, self.error[idx] * good[:, :, None])
        update = (self.project.T[idx].transpose(1, 2) @ coeff).squeeze(-1).T
        return self.skip + update

    def single(self):
        return torch.cat([self.skip, self.columns(np.eye(24, dtype=bool))], dim=1)

    def all_columns(self, masks):
        return torch.cat([self.single(), self.columns(masks[:-2]), self.columns(masks[-2:-1]),
                          self.columns(masks[-1:])], dim=1)


def orders():
    ids = list(range(9))
    random.Random(12009).shuffle(ids)
    for src in range(9):
        loc = ids.index(src)
        for direction in (1, -1):
            yield [ids[(loc + direction*t) % 9] for t in range(9)]


def choose(feedback, cohort, src, reverse):
    # Deltas for three subsequent training services, with no look-ahead.
    v = feedback[1:, 0, 1:] - feedback[1:, 0, :1]
    delayed = v.mean(0)
    current = feedback[0, 0, 1:] - feedback[0, 0, 0]
    selected = np.zeros((len(GROUP), 24), bool)
    for i, value in enumerate([delayed, current]):
        selected[i, np.argsort(-value, kind="stable")[:6]] = True
    ids = list(range(24))
    random.Random(120000 + 100*cohort + 2*src + reverse).shuffle(ids)
    for i in range(4):
        selected[i+2, ids[6*i:6*i+6]] = True
    selected[6] = True
    selected[7] = ((v > 0).sum(0) >= 2) & (delayed > v.std(axis=0, ddof=1) / np.sqrt(3.))
    assert (selected[:6].sum(1) == 6).all() and (selected[2:6].sum(0) == 1).all()
    return selected

def probe(task, w):
    e = task[2]
    pred = (e.p.x @ w).cpu().numpy()
    return e.score(pred)


def inputs(tasks, order, masks):
    candidates = tasks[order[0]][1]
    shared = []
    for i in order:
        shared.append(tasks[i][0])
        yield Fits(shared, candidates).all_columns(masks)


def verify(w, tasks, order, masks, k):
    # Spot-check a single edit and an actual joint edit by an independent full solve.
    src = order[0]
    shared = [tasks[i][0] for i in order[:k+1]]
    errors = []
    for j, ids in ((0, []), (1, [0]), (25, np.flatnonzero(masks[0])),
                   (31, range(24)), (32, np.flatnonzero(masks[-1]))):
        direct = plain(torch.cat(shared + [tasks[src][1][i] for i in ids]))
        errors.append(float((direct - w[:, j:j+1]).abs().max().item()))
    assert max(errors) < 1.e-8, errors
    return max(errors)


def flow(tasks, order, cohort, reverse, check):
    src = order[0]
    shared = []
    receipts = []
    for task in order[:4]:
        shared.append(tasks[task][0])
        pred = Fits(shared, tasks[src][1]).single()
        receipts.append(probe(tasks[task], pred))
    feedback = np.stack(receipts)
    assert feedback.shape == (4, 3, 25) and np.isfinite(feedback).all()
    masks = choose(feedback, cohort, src, reverse)
    # All selections are now sealed. Evaluation uses separate cases. The
    # candidate bundle is admitted at the end of task 3 with all anchors intact.
    scores = []
    previous = None
    errors = []
    for k, w in enumerate(inputs(tasks, order, masks)):
        assert w.shape == (2048, 33) and torch.isfinite(w).all()
        task = tasks[order[k]]
        if (k in (0,3,8)) and check:
            errors.append(verify(w, tasks, order, masks, k))
        if k < 4:
            observed = probe(task, w[:, :25])
            assert np.allclose(observed, feedback[k], rtol=0, atol=1.e-10)
        current = task[3]
        # The source and the first three services are replay audits for bundles.
        before = previous if previous is not None else w
        scores.append(torch.stack([(current @ a).T >= .5 for a in (before, w)]))
        previous = w
    end = torch.cat([(tasks[i][3] @ previous).T >= .5 for i in order], dim=1)
    out = torch.cat([torch.cat(scores, dim=2), end.unsqueeze(0)], dim=0)
    pos = np.concatenate([tasks[t][4] for t in order])
    assert out.shape == (3, 33, len(pos))
    return dict(order=order, feedback=feedback, masks=masks, pos=pos,
                predictions=out.cpu().numpy()), max(errors, default=0.)


@torch.no_grad()
def main():
    assert torch.cuda.device_count() == 1
    assert not (HERE / "complete.json").exists()
    assert not any((HERE / f).exists() for f in
                   ("labels.json", "local_ids.json", "reference.json", "answers.json"))
    clock = time.monotonic()
    src = ROOT / "trial120"
    assert (src / "exit1").read_text().strip() == "0"
    cohorts = load_packets(src, "cuda")
    meta = dict(device=torch.cuda.get_device_name(), groups=GROUP, scorers=SCORERS,
                evidence=[], parts=[], max_diff=0.)
    for c, tasks in enumerate(cohorts):
        meta["evidence"].append([[int(t[2].call.sum()), int(t[2].request.sum())] for t in tasks])
        for j, order in enumerate(orders()):
            data, err = flow(tasks, order, c, j % 2, j == 0)
            path = HERE / f"out{c}_{j:02d}.npz"
            np.savez_compressed(path, **data)
            meta["parts"].append(path.name)
            meta["max_diff"] = max(meta["max_diff"], err)
            print("sealed", c, j, round(time.monotonic()-clock, 2), flush=True)
    meta.update(peak=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-clock)
    (HERE / "complete.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
