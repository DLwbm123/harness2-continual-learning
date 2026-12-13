"""Run offline. Do not copy this module or the scoring references to the learner."""
from plan101 import N, D, K, G, CUTS, HERE, ROOT, SEEDS, stage, mix, storage
import json
import sys
import random
import time

sys.path.insert(0, str(stage(69)))
from multidata import DOMAIN


def targets():
    with (stage(69) / "recorded/decisions.jsonl").open() as f:
        y = [json.loads(row)["target"] for row in f]
    assert len(y) == N+D and set(y) == set(range(K))
    return y


def by_domain(y):
    return [[i for i,k in enumerate(y) if DOMAIN[k] == d] for d in range(G)]


def packet(ids, y, seed, offset=0, cuts=CUTS):
    out = []
    for a,b in zip(cuts, cuts[1:]):
        q = ids[a:b]
        assert len(q) == b-a
        table = [j//15 for j in range(K)]
        random.Random(seed*1000000 + offset*10000 + a + 37).shuffle(table)
        # This priority depends on request identity, never on model ranking.
        priority = random.Random(seed*1000000 + offset*10000 + a + 5037).sample(sorted(q), len(q))
        out.append(dict(ids=q, priority=priority, table=table, receipts=[table[y[j]] for j in q]))
    return out


def stream(seed, y):
    groups = by_domain(y[:N])
    blocks = []
    for d in mix(seed):
        ids = random.Random(seed*100 + d).sample(groups[d], CUTS[-1])
        blocks.append(packet(ids,y,seed,d))
    assert len({i for b in blocks for p in b for i in p["ids"]}) == G*CUTS[-1]
    return blocks


def main():
    folder = storage(ROOT/"runs"/HERE.name)
    if not (folder/"start").exists():
        (folder/"start").write_text(str(time.time()))
    y = targets()
    d = json.loads((ROOT/"runs/phase69/inputs.json").read_text())
    assert len(d["test"]) == D and all(type(s) is str for s in d["test"])
    data = dict(streams=[stream(s,y) for s in SEEDS], probes=d["test"])
    (folder/"inputs.json").write_text(json.dumps(data,separators=(",",":")))
    print("Streams", len(data["streams"]), "probes", len(d["test"]))


if __name__ == "__main__":
    main()
