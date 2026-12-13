"""All ranks use only the three arrived training probes. Stable input-order tie breaking."""
import random
import numpy as np

ARMS = ("persist", "delay", "draw0", "draw1", "draw2", "draw3",
        "mean", "last", "positive", "immediate", "skip", "all")
SCORED = ("persist", "delay", "mean", "last", "positive")


def orders():
    for seed in range(12300,12304):
        items = list(range(8))
        random.Random(seed).shuffle(items)
        for start in range(8):
            i = items.index(start)
            for d in (1,-1):
                yield [items[(i+d*k)%8] for k in range(8)]


def random_masks(group, index):
    out = np.zeros((5,4,24), dtype=bool)
    for s in range(5):
        rows = list(range(24))
        random.Random(123000 + group*1000 + index*10 + s).shuffle(rows)
        for j in range(4):
            out[s,j,rows[6*j:6*j+6]] = True
    return out


def top(value):
    assert value.shape == (24,) and np.isfinite(value).all()
    m = np.zeros(24, dtype=bool)
    m[np.argsort(-value, kind="stable")[:6]] = True
    return m


def choose(name, segment):
    d = segment.mean(1)
    if name == "delay":
        value = np.stack([segment[j,j] for j in range(3)]).mean(0)
    elif name == "mean":
        value = d.mean(0)
    elif name == "last":
        value = d[-1]
    else:
        assert name in ("persist","positive")
        value = d.min(0)
    mask = top(value)
    if name == "positive":
        mask &= value > 0
    return mask
