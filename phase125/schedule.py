"""Fixed choice rules. The four joint and one-sided scorers run on their own histories."""
import random
import numpy as np

ARMS = ("joint","retention","plasticity","raw_joint","persist","delay","immediate",
        "draw0","draw1","draw2","draw3","skip","all")
ESTIMATE = ARMS[:4]
REFERENCE = ARMS[4:6]


def midrank(x):
    x = np.asarray(x)
    d = x[..., :, None] - x[..., None, :]
    return (d > 0).sum(-1) + .5*(d == 0).sum(-1)


def values(old, changes):
    # old: one row per task up to and including the source.
    # changes: relative score of adding the candidate before and after adaptation.
    r = old.mean(0)
    a, b = changes
    p = (b-np.maximum(a,0.)).mean(0)
    raw = (b-a).mean(0)
    return dict(joint=midrank(r)+midrank(p), retention=r, plasticity=p,
                raw_joint=midrank(r)+midrank(raw))


def previous(name, segment):
    if name == "delay":
        return top(np.diagonal(segment, axis1=0,axis2=1).mean(-1))
    assert name == "persist"
    return top(segment.mean(1).min(0))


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
