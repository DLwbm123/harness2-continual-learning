"""Local-only scoring once the learner has exited. No evaluation key on the GPU host."""
from pathlib import Path
from collections import Counter, defaultdict
import json
import random
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs" / HERE.name
JOB = OUT / "121"
PUBLIC = HERE / "recorded"


def selections(feedback, c, src, reverse):
    before = feedback[0, 0, 1:] - feedback[0, 0, 0]
    v = feedback[1:, 0, 1:] - feedback[1:, 0, :1]
    m = np.zeros((8, 24), dtype=bool)
    for j, s in enumerate([v.mean(0), before]):
        m[j, sorted(range(24), key=lambda i: -s[i])[:6]] = True
    ids = list(range(24))
    random.Random(120000 + 100*c + 2*src + reverse).shuffle(ids)
    for j in range(4):
        m[2+j, ids[6*j:6*j+6]] = True
    m[6] = True
    m[7] = ((v > 0).sum(0) >= 2) & (v.mean(0) > v.std(0, ddof=1) / np.sqrt(3.))
    return m


def sealed():
    for n in ["120", "121"]:
        files = sorted((OUT / n).glob("exit*"))
        assert files and files[-1].read_text().strip() == "0"
    meta = json.loads((JOB / "complete.json").read_text())
    assert meta["max_diff"] < 1.e-8 and len(set(meta["parts"])) == 36
    assert meta["groups"] == ["delay","immediate","draw0","draw1","draw2","draw3","all","gate"]
    data = []
    ring = list(range(9))
    random.Random(12009).shuffle(ring)
    for c in range(2):
        group = []
        for j in range(18):
            src, flip = divmod(j, 2)
            name = f"out{c}_{j:02d}.npz"
            assert name in meta["parts"]
            with np.load(JOB / name, allow_pickle=False) as f:
                row = {k: f[k] for k in f.files}
            expected = [ring[(ring.index(src) + (1-2*flip)*i) % 9] for i in range(9)]
            assert row["order"].tolist() == expected
            assert np.array_equal(row["masks"], selections(row["feedback"], c, src, flip))
            assert row["predictions"].dtype == bool and row["predictions"].shape == (3,33,len(row["pos"]))
            assert np.isfinite(row["feedback"]).all()
            assert (row["pos"][:, 0] == c).all()
            assert row["pos"][:, 2].min() == 48 and row["pos"][:, 2].max() == 95
            group.append(row)
        data.append(group)
    return data, meta


def answers():
    from select_rows import read
    locs = json.loads((OUT / "local_ids.json").read_text())
    specs = json.loads((OUT / "inputs.json").read_text())["specs"]
    by_file = defaultdict(list)
    ref = [[None]*48 for _ in locs]
    counts = Counter()
    assert len(locs) == 18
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


def score(c, row, ref):
    pred = row["predictions"]
    offset = 0
    ok = np.empty((3, 33, 9, 48), dtype=bool)
    blocks = []
    for k, task in enumerate(row["order"]):
        for d, y in enumerate(ref[9*c + task]):
            b = pred[:, :, offset:offset+y.size].reshape(3, 33, *y.shape)
            ok[:, :, k, d] = (np.maximum.accumulate(b, axis=2) == y).all(axis=(2, 3))
            offset += y.size
            blocks.extend([[c, task, 48+d, t, j] for t in range(len(y)) for j in range(y.shape[1])])
    assert offset == pred.shape[-1] and np.array_equal(blocks, row["pos"])
    assert np.array_equal(ok[1, :, -1], ok[2, :, -1])
    if not row["masks"][-1].any():
        assert np.array_equal(pred[:, 0], pred[:, -1])
    return ok


def main():
    items, meta = sealed()
    ref, counts = answers()
    PUBLIC.mkdir(exist_ok=True)
    for c, group in enumerate(items):
        data = {key: np.stack([r[key] for r in group]) for key in ("masks", "order", "feedback")}
        data["hits"] = np.stack([score(c, row, ref) for row in group])
        data["events"] = np.asarray(meta["evidence"][c])
        assert np.array_equal(data["hits"][0::2, 1, :25, 0], data["hits"][1::2, 1, :25, 0])
        assert np.array_equal(data["hits"][0::2, 2, :25, 0], data["hits"][1::2, 2, :25, 0])
        np.savez_compressed(PUBLIC / f"group{c}.npz", **data)
        print("group", c, data["hits"].shape, "verified")
    (PUBLIC / "audit.json").write_text(json.dumps(counts, indent=2)+"\n")
    print(counts)


if __name__ == "__main__":
    main()
