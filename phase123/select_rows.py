"""Prepare two fresh cohorts. No answer, state, action labels or call arguments."""
from collections import defaultdict
import json
import sys
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "phase123"
sys.path.insert(0, str(ROOT / "phase114"))
from prepare import read, visible, schema, normalize


def users(seq):
    return tuple(normalize(t[1]) for t in seq)


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    clock = OUT / "start"
    if not clock.exists():
        clock.write_text(str(time.time()))
    d71 = json.loads((ROOT / "runs/phase71/inputs.json").read_text())
    d114 = json.loads((ROOT / "runs/phase114/inputs.json").read_text())
    seen = {users(c["turns"]) for b in d71["batches"] for c in b["cases"]}
    seen.update(users(c["turns"]) for c in d71["dev"])
    seen.update(users(c["turns"]) for g in d114["groups"] for rows in g for c in rows)
    d120 = json.loads((ROOT / "runs/phase120/inputs.json").read_text())
    seen.update(users(c["turns"]) for g in d120["groups"] for rows in g for c in rows)
    old = seen.copy()
    specs, lookup = schema(read("schema"))
    available = defaultdict(list)
    for i in range(1, 128):
        for j, r in enumerate(read(f"dialogues_{i:03d}")):
            v = visible(r, specs, lookup)
            if v is None:
                continue
            k = users(v["turns"])
            if k in seen:
                continue
            seen.add(k)
            available[specs[v["spec"]]["service"]].append((i, j, v))
    plan = [
        ["Buses_1", "Events_2", "Flights_1", "Movies_1", "Restaurants_1", "Services_3", "Travel_1", "Weather_1"],
        ["Buses_2", "Events_1", "Flights_1", "Movies_1", "Restaurants_1", "Services_1", "Travel_1", "RentalCars"],
    ]
    available["RentalCars"] = available["RentalCars_1"] + available["RentalCars_2"]
    for n, rows in sorted(available.items()):
        random.Random("123-" + n).shuffle(rows)
    cursors = defaultdict(int)
    groups, ids = [], []
    for names in plan:
        g = []
        for n in names:
            data = available[n][cursors[n]:cursors[n]+96]
            assert len(data) == 96
            cursors[n] += 96
            g.append([v for i,j,v in data])
            ids.append([[i,j,v["spec"],len(v["turns"])] for i,j,v in data[48:]])
        groups.append(g)
    rows = [c for g in groups for b in g for c in b]
    ks = {users(c["turns"]) for c in rows}
    assert len(ks) == len(rows) == 1536 and not old.intersection(ks)
    print(plan, len(ks), sum(len(specs[c["spec"]]["fields"])*len(c["turns"]) for c in rows))
    for name, obj in (("inputs", dict(specs=specs,groups=groups)), ("local_ids",ids)):
        (OUT / (name+".json")).write_text(json.dumps(obj,separators=(",",":"))+"\n")


if __name__ == "__main__":
    prepare()
