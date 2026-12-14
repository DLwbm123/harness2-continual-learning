"""Local audit after learning. Verify every choice and prediction layout before any evaluation state is used."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from schedule import ARMS, ESTIMATE, REFERENCE, previous, values, top, orders, random_masks

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs" / HERE.name
JOB = OUT / "126"
PUBLIC = HERE / "recorded"


def sealed():
    for num in (125,126):
        exits = sorted((OUT / str(num)).glob("exit*"))
        assert exits and exits[-1].read_text().strip() == "0"
    meta = json.loads((JOB/"complete.json").read_text())
    assert meta["max_diff"] < 1.e-8 and tuple(meta["arms"]) == ARMS
    assert len(set(meta["parts"])) == 256
    results = []
    for c in range(4):
        n = 32 if c < 2 else 48
        with np.load(JOB/f"positions{c}.npz", allow_pickle=False) as f:
            pos = f["pos"]
        assert (pos[:,0] == c%2).all() and pos[:,2].min() == 48 and pos[:,2].max() == 47+n
        group = []
        for j,expected in enumerate(orders()):
            name = f"p{c}_{j:02d}.npz"
            assert name in meta["parts"]
            with np.load(JOB/name,allow_pickle=False) as f:
                r = {k:f[k] for k in f.files}
            assert r["order"].tolist() == expected
            assert r["old"].shape == (4,5,5,24) and r["change"].shape == (4,5,2,3,24)
            assert all(np.isfinite(v).all() for v in r.values())
            m = r["masks"]
            assert m.shape == (13,5,24)
            assert np.array_equal(m[7:11].transpose(1,0,2),random_masks(c%2,j))
            assert m[-1].all() and not m[-2].any()
            for s in range(5):
                assert np.array_equal(m[6,s],top(r["local"][s]))
                for a, arm in enumerate(ESTIMATE):
                    v = values(r["old"][a,s,:s+1],r["change"][a,s])
                    assert np.array_equal(m[a,s],top(v[arm]))
                for a,arm in enumerate(REFERENCE):
                    assert np.array_equal(m[ARMS.index(arm),s],previous(arm,r["grid"][a,s]))
            for k in ("old","change","grid"):
                assert np.allclose(r[k][:,0],r[k][0,0],atol=1.e-12,rtol=0.)
            assert np.array_equal(np.diff(r["bound"]), [(pos[:,1]==t).sum() for t in expected])
            for k in ("post","final","stopped","at_end","novel"):
                count = len(pos) - r["bound"][{"novel":4, "stopped":6}.get(k,0)]
                r[k] = np.unpackbits(r[k], axis=-1, count=count, bitorder="little").astype(bool)
            assert (r["post"][:,:r["bound"][3]] == r["post"][0,:r["bound"][3]]).all()
            assert np.array_equal(r["final"][:,r["bound"][-2]:], r["post"][:,r["bound"][-2]:])
            assert (r["at_end"][:,25] == r["final"][0]).all()
            group.append(r)
        results.append((group,pos))
    return results, meta


def answers(src,per_task):
    from select_rows import read
    locs = json.loads((src / "local_ids.json").read_text())
    specs = json.loads((src / "inputs.json").read_text())["specs"]
    by_file = defaultdict(list)
    ref = [[None]*per_task for _ in locs]
    counts = Counter()
    assert len(locs) == 16
    for task, rows in enumerate(locs):
        assert len(rows) == per_task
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
    # Replay user-state decisions. At no time are evaluation states transferred to learning.
    n = len(ref[0])
    expected = np.array([[c,t,d+48,i,j] for t in range(8)
                         for d,y in enumerate(ref[8*c+t]) for i in range(len(y))
                         for j in range(y.shape[1])])
    assert np.array_equal(expected,pos)

    def verify(pred,order):
        shape = pred.shape[:-1]
        out = np.empty((*shape,len(order),n),dtype=bool)
        start = 0
        for k,t in enumerate(order):
            for d,y in enumerate(ref[8*c+t]):
                x = pred[...,start:start+y.size].reshape((*shape,*y.shape))
                out[...,k,d] = (np.maximum.accumulate(x,axis=-2) == y).all(axis=(-2,-1))
                start += y.size
        assert start == pred.shape[-1]
        return out

    bags = {k:[] for k in ("post","final","stopped","at_end","novel")}
    for row in group:
        order = row["order"]
        for k in bags:
            hits = verify(row[k],order[{"novel":4,"stopped":6}.get(k,0):])
            if k in ("at_end","novel"):
                hits = hits.sum(-1).astype("uint8")
            bags[k].append(hits)
    data = {k:np.stack(v) for k,v in bags.items()}
    for k in ("order","masks","old","change","grid","local"):
        data[k] = np.stack([row[k] for row in group])
    return data


def main():
    groups,meta = sealed()
    PUBLIC.mkdir(exist_ok=True)
    counts = []
    for pool,src in enumerate((OUT, OUT.parent/"phase123")):
        ref,audit = answers(src,[32,48][pool])
        counts.append(audit)
        for c in (2*pool,2*pool+1):
            data = score(c%2,*groups[c],ref)
            data["events"] = np.asarray(meta["events"][c])
            np.savez_compressed(PUBLIC/f"group{c}.npz",**data)
            print(c,data["final"].shape,data["at_end"].shape,data["novel"].shape)
    (PUBLIC/"audit.json").write_text(json.dumps(counts,indent=2)+"\n")
    print(counts)


if __name__ == "__main__":
    main()
