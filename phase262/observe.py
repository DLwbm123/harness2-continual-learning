"""Seal numeric results from the independent simulation panel after completion."""

from pathlib import Path
from collections import Counter, defaultdict
import sys, json, os


def read(p):
    assert (p / "exit1").read_text().strip() == "0"
    meta = json.loads((p / "complete.json").read_text())
    curve = json.loads((p / "setup.json").read_text())["curve"]
    orders = meta["sequences"]
    tasks = sorted(orders[0])
    assert len(tasks) == 23 and len(orders) == 4
    files = sorted((p / "packs").glob("*.json"))
    common = ["J1"] if curve else ["F", "A", "H", "P", "J", "N", "B", "C", "X", "Z"]
    streams = ["C0", "C1", "C2", "V0", "V1", "V2"] if curve else ["V", "L"]
    assert len(files) == meta["count"] == (len(common) + len(streams) * 4) * 23
    costs = defaultdict(Counter)
    data = defaultdict(dict)
    for index, k in enumerate(tasks):
        paths = [(4, v) for v in common] + [(o, v) for o in range(4) for v in streams]
        ids = None
        for o, v in paths:
            row = json.loads((p / "packs" / f"{o}_{v}_{index:02d}.json").read_text())
            assert row["task"] == k and row["order"] == o and row["arm"] == v
            if ids is None:
                ids = [t["i"] for t in row["items"]]
            assert 2 <= len(ids) == len(set(ids)) <= 10 and ids == [t["i"] for t in row["items"]]
            costs[v].update(row["cost"])
            pack = []
            for a in row["items"]:
                z = a["metrics"]
                assert (
                    z["success"] == int(z["end"] == 100) and len(a["commands"]) == z["steps"] <= 18
                )
                cmd = a["commands"][0]
                pack.append(
                    dict(
                        i=a["i"],
                        ok=z["success"],
                        raw=z["end"],
                        steps=z["steps"],
                        early=int(z["steps"] == 1 and z["end"] < 0),
                        focus=int(cmd.startswith("focus on ")),
                        move=int(cmd.startswith(("go to ", "teleport to "))),
                    )
                )
            data[k][v if o == 4 else v + str(o)] = pack
    assert sum(len(d[common[0]]) for d in data.values()) == 182
    obj = dict(data=data, orders=orders, costs=costs)
    (p / "measures.json").write_text(json.dumps(obj))
    print("sealed", len(tasks), len(files))


if __name__ == "__main__":
    os.umask(0o077)
    read(Path(sys.argv[1]))
