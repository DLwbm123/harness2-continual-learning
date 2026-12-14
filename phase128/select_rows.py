"""Select fresh operation streams. Only evaluation locations stay in the local key file."""
from pathlib import Path
from collections import defaultdict
import random
import json
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "phase128"
sys.path.insert(0, str(ROOT/"phase114"))
from prepare import visible, read, normalize, schema


def key(c):
    return tuple(normalize(p[1]) for p in c["turns"])


def load(i):
    return json.loads((ROOT/f"runs/phase{i}/inputs.json").read_text())


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    if not (OUT/"start").exists():
        (OUT/"start").write_text(str(time.time()))
    d = load(71)
    used = {key(c) for b in d["batches"] for c in b["cases"]} | {key(c) for c in d["dev"]}
    for old in (114,120,123,125):
        used.update(key(c) for g in load(old)["groups"] for b in g for c in b)
    seen = set(used)
    specs, lookup = schema(read("schema"))
    pool = defaultdict(list)
    for i in range(1,128):
        for j,row in enumerate(read(f"dialogues_{i:03d}")):
            v = visible(row,specs,lookup)
            if v is None:
                continue
            k = key(v)
            if k in seen:
                continue
            seen.add(k)
            b = specs[v["spec"]]
            pool[b["service"], b["intent"]].append((i,j,v))
    for task, rows in pool.items():
        random.Random("128-"+"-".join(task)).shuffle(rows)
    groups, locs, train = [], [], []
    for c in range(2):
        ev = ["Events_1","Events_2"][c]
        plan = [(ev, "FindEvents"), (ev, "BuyEventTickets"), ("Events_2","GetEventDates"),
                ("Flights_1", "SearchOnewayFlight"), ("Flights_1","SearchRoundtripFlights"),
                ("Restaurants_1","FindRestaurants"), [("Services_1","FindProvider"), ("Restaurants_1","ReserveRestaurant")][c],
                [("Movies_1","FindMovies"), ("Flights_1","ReserveRoundtripFlights")][c]]
        batch = []
        for task in plan:
            assert len(pool[task]) >= 48, task
            part = pool[task][:48]
            del pool[task][:48]
            batch.append([v for _,_,v in part])
            train.append([[i,j,v["spec"],len(v["turns"])] for i,j,v in part[:16]])
            locs.append([[i,j,v["spec"],len(v["turns"])] for i,j,v in part[16:]])
        groups.append(batch)
    keys = {key(v) for g in groups for rows in g for v in rows}
    assert len(keys) == 768 and not keys.intersection(used)
    print(len(keys), "new", sum(map(len,locs)), "held out")
    for name, obj in (("inputs",dict(specs=specs,groups=groups)), ("train_ids",train), ("local_ids",locs)):
        (OUT/f"{name}.json").write_text(json.dumps(obj,separators=(",",":"))+"\n")


if __name__ == "__main__":
    prepare()
