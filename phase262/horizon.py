"""Account for early failures and the best possible effect of extending unchanged prefixes."""

from pathlib import Path
import json
import sys


def account(panel):
    rows = []
    for group in panel["data"].values():
        for j, first in enumerate(group["F"]):
            record = {k: a[j] for k, a in group.items()}
            assert all(v["i"] == first["i"] for v in record.values())
            rows.append(record)
    assert len(rows) == 182
    original = [r for r in rows if r["F"]["early"]]
    could_gain = [r for r in rows if not r["F"]["ok"]]
    out = {}
    for a in ("F", "A", "C", "N", "P", "X", "H", "V0", "V1", "V2", "V3"):
        solved = sum(r[a]["ok"] for r in rows)
        full = sum(r[a]["steps"] == 18 and not r[a]["ok"] for r in rows)
        out[a] = dict(
            n=len(rows),
            first_focus=sum(r[a]["focus"] for r in rows),
            first_failure=sum(r[a]["early"] for r in rows),
            first_failure_with_focus=sum(r[a]["focus"] and r[a]["early"] for r in rows),
            success=solved,
            unsolved_at_limit=full,
            upper_bound_pct=round(100 * (solved + full) / len(rows), 4),
            original_first_failures=len(original),
            remained_early_failures=sum(r[a]["early"] for r in original),
            moved=sum(r[a]["move"] for r in original),
            reached_limit_unsolved=sum(r[a]["steps"] == 18 and not r[a]["ok"] for r in original),
            solved_from_early_failures=sum(r[a]["ok"] for r in original),
            other_new_early_failures=sum(r[a]["early"] and not r["F"]["early"] for r in rows),
            gained=sum(r[a]["ok"] for r in could_gain),
            lost=sum(not r[a]["ok"] and r["F"]["ok"] for r in rows),
            gained_also_by_planner=sum(r[a]["ok"] * r["P"]["ok"] for r in could_gain),
            gained_also_by_retrieval=sum(r[a]["ok"] * r["H"]["ok"] for r in could_gain),
        )
    for values in out.values():
        assert values["gained"] - values["lost"] == values["success"] - out["F"]["success"]
    return out


if __name__ == "__main__":
    print(json.dumps(account(json.loads(Path(sys.argv[1]).read_text())), indent=2))
