"""Causal, paired margin fitting and exact leave-one-row contribution on later tasks."""

import math, torch

RIDGE = 0.32
MAX_SHIFT = 2.8


class Rows:
    """Maps sparse target/competitor pairs to a small coefficient matrix."""

    def __init__(self, examples, device="cuda"):
        self.items = examples
        self.subset = sorted({v for r in examples for v in (r["pos"], r["neg"])})
        assert self.subset
        lookup = {v: i for i, v in enumerate(self.subset)}
        self.x = torch.stack([r["x"] for r in examples]).double().to(device)
        self.y = torch.zeros(
            len(examples), len(self.subset), dtype=self.x.dtype, device=self.x.device
        )
        self.q = torch.as_tensor(
            [r["quality"] for r in examples], dtype=self.x.dtype, device=self.x.device
        )
        assert self.q.min() > 0 and self.q.max() <= 1
        for i, r in enumerate(examples):
            if r["pos"] == r["neg"]:
                continue
            a = min(MAX_SHIFT, (r["gap"] + 1.25) / 2)
            self.y[i, lookup[r["pos"]]] = a
            self.y[i, lookup[r["neg"]]] = -a
        self.edit = self.y.square().sum(dim=1) > 0

    def positions(self, task, shots):
        return torch.tensor(
            [i for i, r in enumerate(self.items) if r["task"] == task and r["shot"] < shots],
            device=self.x.device,
            dtype=torch.long,
        )


def inverse(x, w):
    return torch.cholesky_inverse(torch.linalg.cholesky(x @ x.T + torch.diag(RIDGE / w)))


def fit(x, y, w, old=None):
    if len(x) == 0:
        return (
            torch.zeros((x.shape[1], y.shape[1]), device=x.device, dtype=x.dtype)
            if old is None
            else old
        )
    v = y if old is None else y - x @ old
    update = x.T @ (inverse(x, w) @ v)
    return update if old is None else old + update


def marginal(x, y, w, fresh, targets, importance):
    """Exact old-fit-minus-row-deleted predictions without n separate fits.

    For row i let C_i be the contribution of its inclusion to the *old* model's
    prediction on new inputs. Positive gain means deletion raises new squared loss.
    The new rows have never been used to compute the old fit.
    """
    inv = inverse(x, w)
    alpha = inv @ y
    cross = fresh @ x.T
    residual = targets - cross @ alpha
    influence = (cross @ inv) / inv.diag()[None, :]
    delta2 = (importance[:, None] * influence.square()).sum(0) * alpha.square().sum(1)
    linear = (importance[:, None] * influence * (residual @ alpha.T)).sum(0)
    return delta2 + 2 * linear, delta2 + 2 * (
        importance[:, None] * influence.abs() * (residual @ alpha.T).abs()
    ).sum(0)


class Stream:
    """The solver holds only learning events. An installed matrix does not consult them."""

    def __init__(self, rows):
        self.data = rows
        self.old = torch.tensor([], device=rows.x.device, dtype=torch.long)
        self.credit = torch.zeros_like(rows.q)
        self.scale = torch.zeros_like(rows.q)
        self.seq = None
        self.logs = []

    def advance(self, new):
        d = self.data
        n = self.old
        assert not torch.isin(new, n).any()
        x, y, q = d.x[new], d.y[new], d.q[new]
        self.seq = fit(x, y, q, self.seq)
        if len(n) and len(new):
            gain, mass = marginal(d.x[n], d.y[n], d.q[n], x, y, q)
            # Every task has equal maximum influence regardless of trajectory length.
            self.credit[n] += gain / q.sum()
            self.scale[n] += mass / q.sum()
        self.old = torch.cat((n, new))
        ii = self.old
        weight = (self.credit[ii] / (self.scale[ii] + 0.012)).clamp(-1, 1)
        weight = torch.where(d.edit[ii], torch.exp(math.log(3.0) * weight), torch.ones_like(weight))
        self.logs.append(
            {
                "rows": len(ii),
                "new": len(new),
                "helpful": int((weight > 1.05).sum()),
                "harmful": int((weight < 0.95).sum()),
                "edits": int(d.edit[ii].sum()),
            }
        )
        return dict(
            S=self.seq, R=fit(d.x[ii], d.y[ii], d.q[ii]), D=fit(d.x[ii], d.y[ii], d.q[ii] * weight)
        )
