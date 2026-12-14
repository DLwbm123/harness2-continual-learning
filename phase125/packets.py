"""Read 8 tasks per group, with the unmodified single-dialogue target and probe objects."""
import json
import numpy as np
import torch


def load_packets(folder, device, paired, n):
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
        for j in range(8):
            parts = []
            for lo, hi in ((0, 32), (32, 48), (48, 48+n)):
                idx = np.flatnonzero((rows[:, 0] == r) & (rows[:, 1] == j) &
                                     (rows[:, 2] >= lo) & (rows[:, 2] < hi))
                if lo == 48:
                    assert (rows[idx, 6] == -1).all() and len(np.unique(rows[idx,2])) == n
                    test_x = torch.as_tensor(x[idx], dtype=torch.float64, device=device)
                    positions = rows[idx,:5]
                    continue
                a = paired.DialogPacket(idx, rows, x, short, y, long, z, ask, device)
                assert a.n == hi-lo
                parts.append(a)
            support, probe = parts
            # Each support target and hazard depends on its own complete dialogue only.
            w = torch.sqrt(support.risk[:, None])
            features = torch.cat((w * support.x, w * support.targets), dim=1)
            chunks = [features[support.cases == i] for i in range(32)]
            assert all(len(c) > 0 for c in chunks)
            anchor = torch.cat(chunks[:8])
            tasks.append((anchor, chunks[8:], paired.Evidence(probe, rows[probe.ids], ask),
                          test_x, positions))
        groups.append(tasks)
    return groups
