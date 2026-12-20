"""Join judgments to held-back labels and export paired counts after inference ends."""
from pathlib import Path
import gzip
import json
import subprocess
import sys


def read(f):
    raw = f.read_bytes()
    return json.loads(gzip.decompress(raw) if f.suffix == ".gz" else raw)


def counts(item, split):
    score = item["score"]
    assert not score["infrastructure_errors"] and not score.get("agent_exception")
    assert item["trajectory"]["split"] == split
    assert score["instance_id"] == item["trajectory"]["instance_id"]
    assert score["declared_complete"] == (item["reason"] == "answer")
    rows = [v for v in score["atom_scores"] if v["applicable"] is True]
    assert rows and len(rows) == len({x["atom_id"] for x in rows})
    ok = sum(x["correct"] is True for x in rows)
    calls = sum(x["action_type"] == "tool_call" for x in item["trajectory"]["events"])
    return [ok, len(rows), item["reason"], calls, bool(score["agent_failures"])]


def export(root):
    new = root / "trial304"
    old = root / "trial303"
    rec, prior = new / "record", old / "record"
    out = new / "output"
    n = len(list(new.glob("pid*")))
    exits = [int((new / f"exit{i}").read_text()) for i in range(1, n+1)]
    assert exits[-1] == 0
    done = read(out / "done0.json")
    assert (done["initial"], done["reports"], done["judgments"]) == (135, 27, 792)
    assert read(new / "budget.json")["device"] == "4"
    duration = (new / f"exit{n}").stat().st_mtime - int((new / "origin").read_text())
    disk = int(subprocess.check_output(["du", "-s", "-B1", str(new)]).split()[0])
    def peak(file, key):
        return max(json.loads(l)[key] for l in (new / file).read_text().splitlines())
    directory = max(disk, peak("increment.jsonl", "bytes"))
    workspace = peak("storage.jsonl", "delta")
    assert 0 < duration < 14400 and max(directory, workspace) < 50_000_000_000
    done.update(seconds=duration, exits=exits, sampled_max_bytes=directory,
                sampled_max_root_delta=workspace, device=4)
    cohort = read(old / "cohort.json")
    assert len(cohort) == 9 and not list(prior.glob("eval-*.json.gz"))
    tests = []
    test_ids = {}
    for seed in [11, 23, 37]:
        group = read(out / f"initial-{seed}.json")["data"]
        assert len(group) == 9
        for k, g in enumerate(group):
            assert g["k"] == k
            old_tag = f"{seed}-000-{k}-base"
            original = read(old / "output" / f"{old_tag}.json")
            assert original["n"] == 0 and original["family"] == cohort[k]["family"]
            nums = []
            for j in range(5):
                left = read(prior / f"{old_tag}-{j}.json.gz")
                right = read(rec / f"eval-{seed}-{k}-{j}.json.gz")
                uid = right["score"]["instance_id"]
                assert uid == left["score"]["instance_id"] and left["visible"][0] == right["visible"][0]
                assert left["trajectory"]["checkpoint"] == right["trajectory"]["checkpoint"] == 0
                if seed == 11:
                    assert uid not in test_ids
                    test_ids[uid] = (k, j)
                assert test_ids[uid][0] == k
                a, b = counts(left, "test"), counts(right, "test")
                assert a[1] == b[1] and b[:4] == [g[t][j] for t in ("correct", "total", "stops", "calls")]
                nums.append(b)
                tests.append(dict(seed=seed, family=k, case=test_ids[uid][1], old=a, new=b))
            official = read(rec / f"eval-{seed}-{k}-report.json.gz")["pooled"]
            assert abs(official["fsr"] - sum(v[0] == v[1] for v in nums)/5) < 1e-8
            assert abs(official["amr"] - sum(v[0] for v in nums)/sum(v[1] for v in nums)) < 1e-8
    assert len(test_ids) == 45 and len(tests) == 135
    inbox = read(new / "inputs.gz")
    judgments, seen, acquired = [], set(), set()
    for first in range(0, 792, 36):
        batch = read(out / f"judge-{first:03d}.json")["data"]
        predictions = read(rec / f"judge-{first:03d}.json.gz")
        assert len(batch) == 36
        for (key, flag), pred, entry in zip(batch, predictions, inbox[first:first+36], strict=True):
            assert key not in seen and key == entry[0]
            seen.add(key)
            assert pred["outcome"] in ("success", "failure") and flag == (pred["outcome"] == "success")
            _, s, f, arm, step = key.split("-")
            assert int(s) in (11, 23, 37) and arm in ("reasoningbank", "ace")
            assert 1 <= int(step) <= cohort[int(f)]["train"]
            src = read(prior / (key + ".json.gz"))
            obs = read(old / "output" / (key + ".json"))
            assert type(obs["self_success"]) is bool
            assert src["visible"] == entry[1] and src["reason"] == entry[2] == obs["stop"]
            ok, total, stop, calls, tool_error = counts(src, "acquisition")
            actual = ok == total
            assert actual == obs["solved"]
            acquired.add(src["score"]["instance_id"])
            judgments.append(dict(seed=int(s), family=int(f), arm=arm, position=int(step),
                                  old=obs["self_success"], new=flag, truth=actual,
                                  clean=(stop == "answer" and calls > 0 and not tool_error)))
    assert len(judgments) == len(seen) == 792
    assert len(acquired) == 132 and acquired.isdisjoint(test_ids)
    assert len(list(rec.glob("eval-*.json.gz"))) == 162
    return dict(resources=done, tests=tests, judgments=judgments)


if __name__ == "__main__":
    print(json.dumps(export(Path.cwd()), allow_nan=False))
