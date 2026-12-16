"""Training-only diagnostics. All targets in this file are unlabeled policy disagreements."""

import json, sys
from pathlib import Path
from collections import Counter
import torch
from fit import Rows, Stream
from sequence import ordering


def report(records, seq):
    d = Rows(records, device="cpu")
    stream = Stream(d)
    valid = []
    for r in records:
        valid.append((d.subset.index(r["pos"]), d.subset.index(r["neg"]), r["gap"]))
    valid = torch.tensor(valid, dtype=torch.double)
    pos, neg, g = valid[:, 0].long(), valid[:, 1].long(), valid[:, 2]

    def reach(w, inds):
        shift = (d.x[inds] @ w).clamp(-3, 3)
        gain = shift[torch.arange(len(inds)), pos[inds]] - shift[torch.arange(len(inds)), neg[inds]]
        return (gain > g[inds]) & d.edit[inds]

    counter = Counter()
    prev = None
    for k in seq:
        subset = d.positions(k, 1000)
        if prev is not None:
            for name, mat in prev.items():
                counter[name + "_pre"] += int(reach(mat, subset).sum())
        states = stream.advance(subset)
        for name, mat in states.items():
            counter[name + "_immediate"] += int(reach(mat, subset).sum())
        prev = states
    for name, mat in states.items():
        counter[name + "_end"] = int(reach(mat, stream.old).sum())
        counter[name + "_norm"] = round(float(mat.norm()), 4)
    counter.update(stream.logs[-1])
    counter["relative_matrix_change"] = round(
        float((states["D"] - states["R"]).norm() / states["R"].norm().clamp_min(1e-10)), 5
    )
    counter["gap_median"] = round(float(g[d.edit].median()), 5) if any(d.edit) else None
    counter["gap_over_cap"] = int((g >= 6).sum())
    return dict(counter)


def run(p):
    torch.set_num_threads(1)
    records = torch.load(p / "data.pt", map_location="cpu", weights_only=True)
    tasks = list(json.loads((p / "complete.json").read_text())["diagnostics"])
    result = [report(records, seq) for seq in ordering(tasks)]
    print(result)
    (p / "diagnostic.json").write_text(json.dumps(result))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
