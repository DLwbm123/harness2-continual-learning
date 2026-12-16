"""Decompose refreshed minus fixed readout on identical, already sealed episodes."""

from pathlib import Path
import json
import sys
import numpy as np
from joint_summary import read
from analyze import ci


def breakdown(d, a):
    frozen = d["F"]["ok"]
    repeat = d["A"]["ok"]
    x = d[a]["ok"]
    c = d["C"]["ok"]
    g = d[a + "g"]["ok"]
    u = d[a + "u"]["ok"]
    agree = frozen == repeat
    good = agree & (frozen == 1)
    bad = agree & (frozen == 0)
    groups = dict(
        acquired=bad & (x == 1),
        unresolved=bad & (x == 0),
        retained=good & (x == 1),
        regression=good & (x == 0),
        unstable=np.broadcast_to(~agree, x.shape),
    )
    assert np.all(np.stack(list(groups.values())).sum(0) == 1)
    out = {}
    for k, mask in groups.items():
        diff = (u - g) * mask
        out[k] = dict(
            n=int(mask.sum()),
            native_success=int(x[mask].sum()),
            head_alone=int((mask * c).sum()),
            fixed=int(g[mask].sum()),
            refreshed=int(u[mask].sum()),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            orders=diff.sum((1, 2)).tolist(),
            contribution_ci=ci(100 * diff.mean((0, 2))),
        )
    assert sum(v["wins"] - v["losses"] for v in out.values()) == int(u.sum() - g.sum())
    assert sum(v["n"] for v in out.values()) == 480
    return out


if __name__ == "__main__":
    _, _, _, data, _ = read(Path(sys.argv[1]), False)
    print(json.dumps({a: breakdown(data, a) for a in "SRD"}, indent=2))
