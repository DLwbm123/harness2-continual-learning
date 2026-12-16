"""Additional paired comparisons using released task counts, with topic sensitivity."""

from pathlib import Path
import json
import numpy as np
from analyze import ci


def compare(joint):
    tasks = joint["tasks"]
    family = np.array([joint["topics"][t] for t in tasks])
    groups = sorted(set(family))
    assert len(tasks) == 15 and len(groups) == 5
    counts = {a: np.array([joint["counts"][t][a] for t in tasks]) for a in joint["metrics"]}
    out = {}
    for pair in ("Sg-F", "Sg-S", "Sg-R", "Sg-Rg", "Sg-Dg", "Sg-C", "Su-Sg"):
        a, b = pair.split("-")
        net = counts[a] - counts[b]
        assert net.shape == (15, 2)
        d = 100 * net.mean(1) / 16
        stat = ci(d)
        if pair in joint["pairs"]:
            assert stat == joint["pairs"][pair]["macro_ci"]
        out[pair] = dict(
            macro_ci=stat,
            order_net=net.sum(0).tolist(),
            positive_tasks=int((d > 0).sum()),
            negative_tasks=int((d < 0).sum()),
            per_topic_order_net={g: net[family == g].sum(0).tolist() for g in groups},
            omitting_one_topic={g: ci(d[family != g]) for g in groups},
        )
    return out


if __name__ == "__main__":
    src = Path(__file__).parent / "recorded" / "joint.json"
    print(json.dumps(compare(json.loads(src.read_text())), indent=2))
