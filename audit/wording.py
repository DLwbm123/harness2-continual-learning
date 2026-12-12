"""Post hoc wording contrast. No model calls. Run with Python 3.10+."""
from pathlib import Path
import json
import random
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
OPS = ("comment", "rule", "effective")
rows = defaultdict(dict)
src = ROOT / "phase47/recorded/decisions.jsonl"
with src.open() as f:
    for line in f:
        r = json.loads(line)
        assert OPS[r["known_choice"]] == r["op"]
        pair = rows[r["id"], r["op"]]
        assert r["style"] not in pair
        pair[r["style"]] = r
assert len(rows) == 2199
cells = defaultdict(Counter)
by_month = defaultdict(list)
for (_, op), p in rows.items():
    a, b = p["original"], p["novel"]
    assert a["date"] == b["date"] and a["label"] == b["label"]
    x = tuple(int(s[m] == s["label"]) for m in ("base", "known") for s in (a,b))
    for key in (op, "all"):
        cells[key][x] += 1
    by_month[a["date"][:7]].append(x[2]-x[3]-x[0]+x[1])
assert len(by_month) == 12
blocks = [(sum(v),len(v)) for _,v in sorted(by_month.items())]
def delta(draw):
    return 100 * sum(x for x,n in draw) / sum(n for x,n in draw)
rng = random.Random(470)
boot = sorted(delta(rng.choices(blocks, k=len(blocks))) for _ in range(4000))
print("Pairs by task. Values are counts correct. Gap change in percentage points.")
print("task n frozen-original frozen-new trained-original trained-new change")
for k in (*OPS, "all"):
    t = cells[k]
    n = sum(t.values())
    u,v,w,z = [sum(x[j]*c for x,c in t.items()) for j in range(4)]
    print(k,n,u,v,w,z,round(100*(w-z-u+v)/n,2))
print("Descriptive paired month bootstrap 95% interval:",round(boot[99],2),round(boot[3899],2))
print("Original and new outcomes after adaptation, 1 means correct:",
      dict(sum((Counter({x[2:]:c}) for x,c in cells["all"].items()),Counter())))
print("Each key is frozen-original, frozen-new, trained-original, trained-new.")
for x,c in sorted(cells["all"].items()):
    print("".join(map(str,x)), c)
