"""Verify sign and magnitude against actual per-row deletions on synthetic data."""

import torch
import torch.nn.functional as F
from fit import fit, marginal


def main():
    torch.manual_seed(23)
    worst = 0.0
    for dim in [5, 12, 64]:
        x = F.normalize(torch.randn(20, dim, dtype=torch.float64), dim=1)
        y = torch.randn(20, 6, dtype=torch.float64)
        w = torch.rand(20, dtype=torch.float64) + 0.2
        f, t, q = x[14:], y[14:], w[14:]
        x, y, w = x[:14], y[:14], w[:14]
        g, s = marginal(x, y, w, f, t, q)

        def err(keep):
            return ((f @ fit(x[keep], y[keep], w[keep]) - t).square().sum(1) * q).sum()

        a = torch.arange(len(x))
        base = err(a)
        ref = torch.stack([err(a != i) - base for i in a])
        worst = max(worst, float((g - ref).abs().max()))
        assert torch.allclose(g, ref, rtol=1e-8, atol=1e-8)
        assert (g.abs() <= s + 1e-10).all()
    print("largest absolute error in 42 individual refits", worst)


if __name__ == "__main__":
    main()
