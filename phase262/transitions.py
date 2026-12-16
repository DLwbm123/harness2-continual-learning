"""Attribute old-task changes by matched transitions on the same unassisted LoRA."""

from pathlib import Path
import json
import sys
import numpy as np

from joint_summary import read, NOW
from analyze import ci


def transitions(final, immediate):
    keys, topics, orders, end, m = read(final, False)
    names, labels, seqs, start, m2 = read(immediate, True)
    assert (keys, topics, orders) == (names, labels, seqs)
    keep = np.array([[t != s[-1] for t in keys] for s in orders])
    assert keep.any(0).all()
    for j in range(2):
        assert m["probes"][f"{j}_S"] == m2["probes"][f"{j}_22"]
    ref = start["S"]["ok"], end["S"]["ok"]
    result = {}
    differences = {}
    for a in NOW:
        before = start[a]["ok"]
        after = np.broadcast_to(end[a]["ok"], before.shape)
        change = after - before
        part = (change.mean(2) * keep).sum(0) / keep.sum(0)
        differences[a] = part
        count = lambda v: int(v[keep].sum())

        def breakdown(mask):
            return dict(
                n=count(mask),
                initial=count(mask * before),
                last=count(mask * after),
                lost=count(mask & (change < 0)),
                gained=count(mask & (change > 0)),
            )

        def omit(selector):
            return ci(100 * part[np.array(selector)])

        result[a] = dict(
            total=breakdown(np.ones_like(before, dtype=bool)),
            per_native_pair={
                f"{i}{j}": breakdown((ref[0] == i) & (ref[1] == j)) for i in (0, 1) for j in (0, 1)
            },
            retest={
                k: int(np.sum(change[i, keys.index(k)] != 0))
                for i, s in enumerate(orders)
                for k in [s[-1]]
            },
            excluding_both_last=omit(keep.all(0)),
            excluding_one_topic={
                fam: omit([topics[k] != fam for k in keys]) for fam in sorted(set(topics.values()))
            },
            growth=ci(100 * part),
        )
    out = {f"Sg-{b}": ci(100 * (differences["Sg"] - differences[b])) for b in ("S", "C", "R", "Su")}
    return dict(arms=result, growth_difference=out)


if __name__ == "__main__":
    print(json.dumps(transitions(*map(Path, sys.argv[1:])), indent=2))
