"""At the scoring site only. Export paired correctness and failure types without answers or texts."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "runs" / "phase292"
DEST = ROOT / "phase292" / "recorded"
STAGES = ("s0", "a", "b", "be", "c", "ce")
SUBJECTS = ("Anatomy", "Biochemistry", "Dental")


def read(k):
    return json.loads((PRIVATE / k).read_text())


def extract(allow_partial=False):
    keys = [read(f"key{i}.json") for i in range(3)]
    assert all(len(k) == 320 and all(x in (0, 1, 2, 3) for x in k) for k in keys)
    records = {}
    for stage in STAGES:
        rows = []
        for i, subject in enumerate(SUBJECTS):
            fn = f"{stage}_{i}.json"
            if allow_partial and not (PRIVATE / fn).is_file():
                break
            obs = read(fn)
            assert len(obs) == 320 and all(
                set(x) == {"pred", "length", "cap"}
                and x["pred"] in range(-1, 4)
                and 0 <= x["length"] <= 192
                for x in obs
            )
            flags = [int(x["pred"] == y) for x, y in zip(obs, keys[i])]
            rows.append(
                dict(
                    subject=subject,
                    ok=flags,
                    invalid=[int(x["pred"] < 0) for x in obs],
                    cap=[int(x["cap"]) for x in obs],
                    mean_length=sum(x["length"] for x in obs) / 320,
                )
            )
        if len(rows) < 3:
            continue
        scores = [sum(x["ok"]) for x in rows]
        print(stage, scores, sum(scores), round(100 * sum(scores) / 960, 3), flush=True)
        records[stage] = rows
    if not allow_partial:
        assert len(records) == 6
        DEST.mkdir(exist_ok=True)
        (DEST / "outcomes.json").write_text(json.dumps(records, separators=(",", ":")) + "\n")
        train = {}
        for key in [
            "setup",
            "g1",
            "g2",
            "g3",
            "g3e",
            "fisher1",
            "fisher2",
            "fit_a",
            "fit_b",
            "fit_be",
            "fit_c",
            "fit_ce",
        ]:
            item = read(key + ".json")
            if key in ("g1", "g2", "g3", "g3e"):
                flags = item.pop("accepted_flags")
                assert len(flags) == item["n"] == 1000 and sum(flags) == item["accepted"]
                if key == "g3":
                    ordinary = flags
                if key == "g3e":
                    train["last_pool_overlap"] = {
                        "both": sum(x * y for x, y in zip(ordinary, flags)),
                        "ordinary_only": sum(x * (1 - y) for x, y in zip(ordinary, flags)),
                        "ewc_only": sum(y * (1 - x) for x, y in zip(ordinary, flags)),
                    }
            train[key] = item
        (DEST / "training.json").write_text(json.dumps(train, indent=2) + "\n")
    return records


if __name__ == "__main__":
    extract("--progress" in sys.argv)
