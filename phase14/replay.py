"""Enumerate four-interface rollouts and reuse the original online controller."""
import ast
from collections import Counter, defaultdict
import gzip
from itertools import combinations, permutations
import json
from pathlib import Path
import sys

KEYS = range(4)
ARMS = ("point", "immediate", "confirmed", "observed", "version")


def load_update(path):
    # The archived module performs inference setup on import. Use its exact pure updater.
    tree = ast.parse(path.read_text())
    updater, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "update")
    scope = {}
    exec(compile(ast.Module(body=[updater], type_ignores=[]), str(path), "exec"), scope)
    return scope["update"]


def replay(update, arm, upgraded, early, order):
    state = {(0, i): (False,) for i in KEYS}
    history, seen = [], {}
    registry = {"r1": False}
    misses, damages = [], []
    for step, key in enumerate(order + order, 1):
        deployed = upgraded if early is None or step >= 5 else {early}
        current = key in deployed
        if arm == "version":
            manifest = ["r2" if i in deployed else "r1" for i in KEYS]
            registry[manifest[key]] = current
            predicted = [registry.get(tag, False) for tag in manifest]
        elif arm == "observed":
            seen[key] = current
            expand = len(seen) >= 2 and all(seen.values())
            predicted = [seen.get(i, expand) for i in KEYS]
        else:
            update(arm, state, history, [0], step, (0, key), (current,))
            predicted = [state[0, i][0] for i in KEYS]
        damages.append(sum(predicted[i] for i in KEYS if i not in deployed))
        misses.append(sum(not predicted[i] for i in deployed))
    final_start = 0 if early is None else 4
    errors = [m+d for m,d in zip(misses, damages)]
    recovery = next((i-final_start+1 for i in range(final_start,8) if not any(errors[i:])), None)
    return damages, misses, recovery


def main(source, dest):
    update = load_update(Path(source))
    out = Path(dest)
    out.mkdir(exist_ok=True, parents=True)
    totals = defaultdict(Counter)
    with gzip.open(out/"runs.jsonl.gz","wt") as handle:
        for size in range(1,5):
            for members in combinations(KEYS,size):
                for early in ([None,*members] if size > 1 else [None]):
                    mode = "simultaneous" if early is None else "staggered"
                    for order in permutations(KEYS):
                        for arm in ARMS:
                            damages, misses, recovery = replay(update, arm, set(members), early, order)
                            c = totals[mode,size,arm]
                            c.update(runs=1, false_positive=sum(damages), false_negative=sum(misses),
                                     recovered=int(recovery is not None), visits=recovery or 0)
                            print(json.dumps([mode,members,early,order,arm,damages,misses,recovery],
                                             separators=(",",":")), file=handle)
    result = []
    for (mode,size,arm), c in totals.items():
        n = c["runs"]
        result.append(dict(mode=mode,size=size,arm=arm,traces=n,
                           accuracy=1-(c["false_positive"]+c["false_negative"])/(32*n),
                           damaged_per_step=c["false_positive"]/(8*n), missed_per_step=c["false_negative"]/(8*n),
                           recovery_visits=c["visits"]/c["recovered"] if c["recovered"] else None,
                           unrecovered=1-c["recovered"]/n))
    assert sum(r["traces"] for r in result if r["arm"]=="point")==1032
    fp, fn, _ = replay(update,"confirmed",{0,1},None,(0,1,2,3))
    assert (fp[1],fn[1]) == (2,0)
    (out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
