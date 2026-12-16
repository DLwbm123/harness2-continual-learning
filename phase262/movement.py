"""Aggregate episode-level action changes; no commands or labels are exported."""

from pathlib import Path
from collections import Counter
import json, sys


def audit(p):
    assert (p / "exit1").read_text().strip() == "0" and (p / "measures.json").is_file()
    assert json.loads((p / "setup.json").read_text())["kind"] == 1
    files = sorted((p / "packs").glob("2_F_*.json"))
    out = {}
    for f in files:
        suffix = f.name.split("_")[-1]
        base = json.loads(f.read_text())["items"]
        plan = next(iter((p / "packs").glob("2_P_" + suffix)), None)
        extra = json.loads(plan.read_text())["items"] if plan is not None else []
        for path in sorted((p / "packs").glob("*_*_" + suffix)):
            block = json.loads(path.read_text())
            name = block["arm"]
            if name not in ("A", "F", "P", "H", "B", "Ce", "Ve", "Re", "Se", "De"):
                continue
            record = out.setdefault(name, Counter())
            for i, (original, item) in enumerate(zip(base, block["items"], strict=True)):
                assert original["i"] == item["i"]
                old = original["commands"]
                new = item["commands"]
                changed = old[0] != new[0]

                def focus(a):
                    return a.startswith("focus on ")

                def nav(a):
                    return a.startswith(("teleport to ", "go to "))

                negative = item["metrics"]["end"] < 0
                record.update(
                    n=1,
                    first_changed=int(changed),
                    any_changed=int(old != new),
                    first_committed=int(focus(new[0])),
                    first_moved=int(nav(new[0])),
                    commit_to_move=int(focus(old[0]) and nav(new[0])),
                    negative=int(negative),
                    immediate_negative=int(negative and len(new) == 1),
                    completed=int(item["metrics"]["success"]),
                    repeats=len(new) - len(set(new)),
                    moves=len(new),
                )
                if extra:
                    assert original["i"] == extra[i]["i"]
                    if extra[i]["commands"][0] != old[0]:
                        record.update(
                            plan_first_different=1, adopted=int(extra[i]["commands"][0] == new[0])
                        )
    return out


if __name__ == "__main__":
    p = Path(sys.argv[1])
    result = audit(p)
    (p / "behavior.json").write_text(json.dumps(result))
    print(len(result))
