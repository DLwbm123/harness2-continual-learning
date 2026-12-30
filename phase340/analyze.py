"""Paired cue comparisons on fixed prefixes. Temperature-zero trials stand alone."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys


NETS = ("base", "r3")
CUES = "NTCG"
FIELDS = ("valid", "first", "toward", "fixed", "menu", "finish", "trunc",
          "missing", "outside", "correctable")
METRICS = ("valid", "toward", "fixed", "menu")
PAIRS = ("G-C", "G-T", "G-N", "C-T", "T-N")


def _align(rows):
    labels, cells = {}, {}
    for r in rows:
        net, cue, idx, rep, q, done = (r[k] for k in ("net", "cue", "idx", "rep", "q", "done"))
        if (net not in NETS or cue not in tuple(CUES)
                or any(type(v) is not int for v in (idx, rep, q, done))
                or idx not in range(80) or rep not in range(3) or q not in range(9) or done not in (0, 1)):
            raise ValueError("invalid checkpoint, cue or prefix metadata")
        if labels.setdefault(idx, (q, done)) != (q, done):
            raise ValueError(f"inconsistent parent or progress for prefix {idx}")
        key = (net, cue, idx, rep)
        if key in cells:
            raise ValueError(f"duplicate observation {key}")
        if any(type(r[k]) is not int or r[k] not in (0, 1) for k in FIELDS):
            raise ValueError(f"expected binary observations for {key}")
        cells[key] = r
    if len(cells) != 2*4*80*3:
        raise ValueError("incomplete paired panel")
    if (Counter(done for q, done in labels.values()) != {0: 51, 1: 29}
            or len({q for q, done in labels.values() if done == 1}) != 8):
        raise ValueError("unexpected progress split")
    return labels, cells


def _contrast(diffs, parents):
    # An interaction may contribute +/-2 to the net but casts only one sign vote.
    n = len(diffs)
    sizes = Counter(parents)
    by_parent = Counter()
    for q, delta in zip(parents, diffs, strict=True):
        by_parent[q] += delta
    win = sum(x > 0 for x in diffs)
    loss = sum(x < 0 for x in diffs)
    pw = sum(x > 0 for x in by_parent.values())
    pl = sum(x < 0 for x in by_parent.values())
    return dict(n=n, win=win, loss=loss, tie=n-win-loss, net=sum(diffs),
                delta_pp=100*sum(diffs)/n, parent_wins=pw, parent_losses=pl,
                parent_net=pw-pl, parent_pp=100*mean(by_parent[q]/sizes[q] for q in sizes))


def _panel(labels, cells, reps):
    result = {"base": {}, "r3": {}, "interaction": {}}
    for done in (0, 1):
        key = str(done)
        which = [(i, rep) for i in range(80) if labels[i][1] == done for rep in reps]
        parents = [labels[i][0] for i, _ in which]
        gaps = {}
        for net in NETS:
            arms = {cue: [cells[net, cue, i, rep] for i, rep in which] for cue in CUES}
            counts = {cue: dict(n=len(group), **{k: sum(r[k] for r in group) for k in FIELDS})
                      for cue, group in arms.items()}
            pairs = {}
            for name in PAIRS:
                left, right = name.split("-")
                pairs[name] = {}
                for field in METRICS:
                    ds = [a[field]-b[field] for a, b in zip(arms[left], arms[right], strict=True)]
                    pairs[name][field] = _contrast(ds, parents)
                    if name == "G-N":
                        gaps[net, field] = ds
            result[net][key] = dict(n=len(which), parents=len(set(parents)), counts=counts, pairs=pairs)
        result["interaction"][key] = {
            field: _contrast([x-y for x, y in zip(gaps["r3", field], gaps["base", field], strict=True)],
                             parents) for field in METRICS}
    return result


def analyze(rows):
    labels, cells = _align(rows)
    greedy = _panel(labels, cells, (0,))
    sampled = _panel(labels, cells, (1, 2))
    pairs = greedy["r3"]["1"]["pairs"]
    primary = pairs["G-C"]["toward"]
    criteria = dict(greedy_net=primary["net"] >= 3, greedy_parents=primary["parent_net"] >= 2,
                    sampled_positive=sampled["r3"]["1"]["pairs"]["G-C"]["toward"]["net"] > 0,
                    greedy_vs_N=pairs["G-N"]["toward"]["net"] > 0)
    return dict(greedy=greedy, sampled=sampled, criteria=criteria, advance=all(criteria.values()))


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent/"recorded/summary.json"
    record = json.loads(path.read_text())
    summary = analyze(record["rows"])
    if "summary" in record and summary != record["summary"]:
        raise SystemExit("paired recomputation differs from saved summary")
    print(json.dumps(summary, indent=2, allow_nan=False))
