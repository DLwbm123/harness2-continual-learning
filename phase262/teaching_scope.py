"""Describe the teaching actions used by every readout, without scoring a learning rule."""

from collections import Counter
from pathlib import Path
import json, sys


def audit(source, panel):
    previous = panel["by_task"]
    by_task = {t: Counter() for t in previous}
    runs = [json.loads(s) for s in (source / "plan.jsonl").read_text().splitlines()]
    marks = json.loads((source / "complete.json").read_text())["marks"]["plan"]
    for trial, record in zip(runs, marks, strict=True):
        t = trial["task"]
        data = by_task[t]
        seen = set()
        assert len(trial["rows"]) == record["steps"]
        data.update(trials=1, success=record["success"], steps=record["steps"])
        for r in trial["rows"]:
            a = r["pick"]
            if (
                not r["legal"]
                or r["seen"]
                or a in seen
                or a.startswith(("look around", "inventory", "task description", "wait"))
            ):
                continue
            seen.add(a)
            travel = a.startswith(("teleport to ", "go to ", "go through "))
            focus = a.startswith("focus ")
            data.update(
                kept=1,
                move=travel,
                focus=focus,
                other=not focus and not travel,
                change=r["changed"],
                change_other_than_move=r["changed"] and not travel,
            )
            if len(seen) == 8:
                break
    assert all(v["trials"] == 2 for v in by_task.values())
    assert sum(c["kept"] for c in by_task.values()) == 109
    groups = {}
    for wanted, name in [(True, "prior_success"), (False, "no_prior_success")]:
        summary = Counter()
        for t, v in by_task.items():
            if bool(sum(previous[t]["correct"]["P"])) == wanted:
                summary.update(v)
        groups[name] = summary
    return dict(by_task=by_task, groups=groups)


if __name__ == "__main__":
    panel = json.loads((Path(__file__).parent / "recorded" / "panel.json").read_text())
    print(json.dumps(audit(Path(sys.argv[1]), panel), indent=2))
