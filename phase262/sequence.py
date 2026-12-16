"""Fit causal-prefix states. Prefix-only vocabularies prevent future label leakage."""

import random
from fit import Rows, Stream


def ordering(tasks):
    seq = sorted(tasks)
    random.Random(262).shuffle(seq)
    return [seq, seq[::-1]]


def prefix(events, tasks, shots):
    index = {k: i for i, k in enumerate(tasks)}
    selected = [
        r for r in events if r["task"] in index and (r["task"] != tasks[-1] or r["shot"] < shots)
    ]
    if not selected:
        return {k: None for k in "SRD"}, dict(rows=0, new=0, helpful=0, harmful=0, edits=0)
    rows = Rows(selected)
    learner = Stream(rows)
    for t in tasks:
        fresh = rows.positions(t, shots if t == tasks[-1] else 1000000)
        states = learner.advance(fresh)
    return {k: (rows.subset, w.float()) for k, w in states.items()}, learner.logs[-1]
