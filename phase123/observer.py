"""Run locally after both cohorts have stopped. Reconstruct masks before opening scoring data."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from schedule import ARMS, SCORED, choose, orders, random_masks, top

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs" / HERE.name
JOB = OUT / "124"
PUBLIC = HERE / "recorded"


def sealed():
    for num in (123,124):
        exits = sorted((OUT / str(num)).glob("exit*"))
        assert exits and exits[-1].read_text().strip() == "0"
    meta = json.loads((JOB/"complete.json").read_text())
    assert meta["max_diff"] < 1.e-8 and tuple(meta["arms"]) == ARMS and tuple(meta["scored"]) == SCORED
    assert len(set(meta["parts"])) == 128
    results = []
    for c in range(2):
        with np.load(JOB/f"positions{c}.npz", allow_pickle=False) as f:
            pos = f["pos"]
        assert (pos[:,0] == c).all() and pos[:,2].min() == 48 and pos[:,2].max() == 95
        group = []
        for j, expected in enumerate(orders()):
            name = f"p{c}_{j:02d}.npz"
            assert name in meta["parts"]
            with np.load(JOB/name, allow_pickle=False) as f:
                r = {k:f[k] for k in f.files}
            assert r["order"].tolist() == expected
            assert r["scores"].shape == (5,5,3,3,24) and np.isfinite(r["scores"]).all()
            m = r["masks"]
            assert m.shape == (12,5,24)
            assert np.array_equal(m[2:6].transpose(1,0,2), random_masks(c,j))
            assert m[-1].all() and not m[-2].any()
            for s in range(5):
                assert np.array_equal(m[9,s], top(r["local"][s]))
                for a, arm in enumerate(SCORED):
                    assert np.array_equal(m[ARMS.index(arm),s], choose(arm,r["scores"][a,s]))
            assert np.allclose(r["scores"][:,0], r["scores"][0,0], atol=1.e-12, rtol=0.)
            assert np.array_equal(np.diff(r["bound"]), [(pos[:,1]==t).sum() for t in expected])
            for k in ("post","final","stopped","paired"):
                n = len(pos) if k != "stopped" else len(pos)-r["bound"][6]
                r[k] = np.unpackbits(r[k], axis=-1, count=n, bitorder="little").astype(bool)
            assert (r["post"][:,:r["bound"][3]] == r["post"][0,:r["bound"][3]]).all()
            assert np.array_equal(r["final"][:,r["bound"][-2]:], r["post"][:,r["bound"][-2]:])
            assert (r["paired"][:,1,25] == r["final"][0]).all()
            assert np.array_equal(r["paired"][-1,0],r["paired"][-1,1])
            group.append(r)
        results.append((group,pos))
    return results, meta


def answers():
    from select_rows import read
    locs = json.loads((OUT / "local_ids.json").read_text())
    specs = json.loads((OUT / "inputs.json").read_text())["specs"]
    by_file = defaultdict(list)
    ref = [[None]*48 for _ in locs]
    counts = Counter()
    assert len(locs) == 16
    for task, rows in enumerate(locs):
        assert len(rows) == 48
        for d, (i, j, spec, n) in enumerate(rows):
            by_file[i].append((task, d, j, spec, n))
    for i, entries in by_file.items():
        records = read(f"dialogues_{i:03d}")
        for task, d, j, spec, n in entries:
            bundle = specs[spec]
            actual = []
            for turn in records[j]["turns"][:2*n:2]:
                relevant = [f for f in turn["frames"] if f["service"] == bundle["service"]]
                assert len(relevant) <= 1
                values = relevant[0]["state"]["slot_values"] if relevant else {}
                actual.append([bool(values.get(k)) for k, _ in bundle["fields"]])
                counts["absent_frames"] += int(not relevant)
            y = np.asarray(actual, dtype=bool)
            counts["dialogues"] += 1
            counts["terminal_mismatch"] += int(not y[-1].all())
            counts["not_monotone"] += int((y[:-1] & ~y[1:]).any())
            ref[task][d] = y
    return ref, dict(counts)


def score(c, group, pos, ref):
    # One row at a time is assessed against its own anonymous dialogue sequence.
    expected = np.array([[c,t,d+48,i,j] for t in range(8)
                         for d,y in enumerate(ref[8*c+t]) for i in range(len(y))
                         for j in range(y.shape[1])])
    assert np.array_equal(expected,pos)
    def verify(pred,order):
        shape = pred.shape[:-1]
        out = np.empty((*shape,len(order),48),dtype=bool)
        start = 0
        for k, t in enumerate(order):
            for d, y in enumerate(ref[8*c+t]):
                x = pred[...,start:start+y.size].reshape((*shape,*y.shape))
                out[...,k,d] = (np.maximum.accumulate(x, axis=-2) == y).all(axis=(-2,-1))
                start += y.size
        assert start == pred.shape[-1]
        return out
    bags = {k:[] for k in ("post","final","stopped","paired")}
    for row in group:
        order = row["order"]
        for k in bags:
            hits = verify(row[k],order[6:] if k == "stopped" else order)
            if k == "paired":
                hits = hits.sum(-1).astype("uint8")
            bags[k].append(hits)
    data = {k:np.stack(v) for k,v in bags.items()}
    for k in ("order","masks","scores","local"):
        data[k] = np.stack([row[k] for row in group])
    return data


def main():
    groups, meta = sealed()
    ref, audit = answers()
    PUBLIC.mkdir(exist_ok=True)
    for c, (group, pos) in enumerate(groups):
        data = score(c,group,pos,ref)
        data["events"] = np.asarray(meta["events"][c])
        np.savez_compressed(PUBLIC/f"group{c}.npz", **data)
        print(c, data["final"].shape, data["paired"].shape)
    (PUBLIC/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit)


if __name__ == "__main__":
    main()
