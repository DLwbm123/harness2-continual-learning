"""Local audit for the fixed snapshot. Use --score only when rebuilding from private predictions."""
import json
import sys
import numpy as np
from report import DATA, ci, sel, rho


def score():
    from observer import OUT, sealed, answers
    p = OUT / "122"
    assert (p / "exit1").read_text().strip() == "0"
    previous, _ = sealed()
    truth, _ = answers()
    for c, streams in enumerate(previous):
        with np.load(p / f"frozen{c}.npz", allow_pickle=False) as f:
            raw = f["prediction"]
        hits = np.zeros((18, 33, 9, 48), dtype=bool)
        for j, item in enumerate(streams):
            assert raw[j].shape == item["predictions"][1].shape
            offset = 0
            for k, task in enumerate(item["order"]):
                for d, y in enumerate(truth[9*c+task]):
                    block = raw[j, :, offset:offset+y.size].reshape(33, *y.shape)
                    hits[j,:,k,d] = (np.maximum.accumulate(block, axis=1) == y).all(axis=(1,2))
                    offset += y.size
            assert offset == raw.shape[2]
        with np.load(DATA / f"group{c}.npz", allow_pickle=False) as f:
            assert np.array_equal(hits[:,:,3], f["hits"][:,1,:,3])
        np.savez_compressed(DATA / f"frozen{c}.npz", hits=hits)


def evaluate(c):
    with np.load(DATA / f"group{c}.npz", allow_pickle=False) as f:
        final = f["hits"][:, 2].sum(-1) * (100./48)
        m = f["masks"][:,0]
        scores = f["feedback"][:, 1:, 0].mean(1)[:, 1:]
    with np.load(DATA / f"frozen{c}.npz", allow_pickle=False) as f:
        arrival = f["hits"].sum(-1) * (100./48)
    assert arrival.shape == final.shape == (18, 33, 9)
    out = {}
    for key, h in (("at3",arrival), ("at8",final), ("change",final-arrival)):
        out[key] = {}
        for name, cols in (("source",slice(0,1)), ("near",slice(1,4)), ("far",slice(4,9)),
                           ("old",slice(0,4))):
            y = h[:,:,cols].mean(2)
            d = y[:,1:25] - y[:,:1]
            v = sel(d,m)
            rand = y[:,27:31].mean(1)
            out[key][name] = dict(single=ci(v), single_lift=ci(v-d.mean(1)),
                                  rho=rho(scores, y[:,1:25]), joint=ci(y[:,25]), random=ci(rand),
                                  joint_lift=ci(y[:,25]-rand), all=ci(y[:,31]), skip=ci(y[:,0]),
                                  immediate=ci(y[:,26]), versus_local=ci(y[:,25]-y[:,26]),
                                  versus_all=ci(y[:,25]-y[:,31]), versus_skip=ci(y[:,25]-y[:,0]))
        z = h[:,:,4:].mean(2) - h[:,:,1:4].mean(2)
        a = z[:,1:25]-z[:,:1]
        out[key]["far_minus_near"] = dict(single_lift=ci(sel(a,m) - a.mean(1)),
                                           joint_lift=ci(z[:,25]-z[:,27:31].mean(1)))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["--score"]:
        score()
    result = [evaluate(c) for c in range(2)]
    for i, c in enumerate(result):
        print("group", i)
        for stage, values in c.items():
            for k, stats in values.items():
                print(stage, k, *[np.round(stats[col],3).tolist() for col in
                                  ("single_lift","joint_lift","joint") if col in stats])
    (DATA/"snapshots.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
