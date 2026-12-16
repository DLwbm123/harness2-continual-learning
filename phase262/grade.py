"""Separate grader. Evaluation policies must terminate and seal every pack first."""

from collections import Counter, defaultdict
from pathlib import Path
import sys, os, zipfile, json
from database import DATA, execute


def grade(p):
    assert (p / "exit1").read_text().strip() == "0"
    sealed = json.loads((p / "complete.json").read_text())
    cfg = json.loads((p / "setup.json").read_text())
    tasks = sorted(sealed["sequences"][0])
    files = sorted((p / "packs").glob("*.json"))
    second = sealed["count"] == len(tasks) * 17
    assert len(files) == len(tasks) * (17 if second else 22) == sealed["count"]
    sim = cfg["kind"] == 1
    keys = ["F", "I1", "I2", "H", "P", "A"]
    seq = ["D0", "D1", "S2", "R2", "D2", "Se", "Re", "De"]
    if second:
        keys = ["F", "J1", "J2", "B", "A"]
        seq = ["V0", "V1", "V2", "C2", "Ce", "Ve"]
    out = defaultdict(dict)
    costs = defaultdict(Counter)
    errors = Counter()
    if not sim:
        with zipfile.ZipFile(DATA / "dev.zip") as z:
            labels = {
                (r["db_id"], r["question_id"]): r["SQL"]
                for r in json.loads(z.read("dev_20240627/dev.json"))
            }
        dev = json.loads((DATA / "dev.json").read_text())
        assert len(labels) == 1534
    for j, k in enumerate(tasks):
        filenames = [f"2_{a}_{j:02d}.json" for a in keys] + [
            f"{o}_{a}_{j:02d}.json" for o in range(2) for a in seq
        ]
        ordered = [json.loads((p / "packs" / f).read_text()) for f in filenames]
        assert all(row["task"] == k for row in ordered)
        ids = [r["i"] for r in ordered[0]["items"]]
        assert len(ids) == len(set(ids)) == (cfg.get("pack_size", 3) if sim else 20)
        assert all([r["i"] for r in a["items"]] == ids for a in ordered)
        if not sim:
            assert ids == [r["i"] for r in dev[k]]
            gold = []
            for i in ids:
                reason, rows = execute(k, labels[k, i])
                if rows is None:
                    errors["reference_failed"] += 1
                if rows == set():
                    errors["reference_empty"] += 1
                gold.append(rows)
        for row in ordered:
            arm = row["arm"]
            order = row["order"]
            assert (order == 2 and arm in keys) or (order in [0, 1] and arm in seq)
            cost = costs[arm]
            cost.update(row["cost"])
            name = arm if order == 2 else f"{arm}{order}"
            out[k][name] = []
        # One example at a time, compare every branch against the same reference
        # objects. Memoization is confined to this example; result rows never leave.
        for z, i in enumerate(ids):
            cache = {}
            base = ordered[0]["items"][z]
            for row in ordered:
                arm = row["arm"]
                order = row["order"]
                name = arm if order == 2 else f"{arm}{order}"
                r = row["items"][z]
                if sim:
                    metrics = r["metrics"]
                    assert metrics["success"] == int(metrics["end"] == 100)
                    assert 1 <= metrics["steps"] <= 18
                    entry = {**metrics, "different": int(r["commands"] != base["commands"])}
                else:
                    sql = r["sql"]
                    if sql not in cache:
                        status, result = execute(k, sql)
                        cache[sql] = dict(
                            success=int(
                                gold[z] is not None and result is not None and result == gold[z]
                            ),
                            reference_ok=int(gold[z] is not None),
                            nonempty=int(bool(gold[z])),
                            executable=int(result is not None),
                            different=int(sql != base["sql"]),
                        )
                    entry = cache[sql]
                out[k][name].append(entry)
        assert len(out[k]) == (17 if second else 22)
        print("graded", j + 1, flush=True)
    result = dict(
        data=dict(out), costs=dict(costs), errors=dict(errors), sequences=sealed["sequences"]
    )
    (p / "measures.json").write_text(json.dumps(result))
    print("done", len(out), dict(errors), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    grade(Path(sys.argv[1]))
