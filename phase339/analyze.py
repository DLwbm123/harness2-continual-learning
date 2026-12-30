"""Recompute anonymous paired contrasts. Only the 50-step A panel sets the gates."""
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path


PARENTS = {"A": tuple(range(10)), "E": (0, 0, 1, 3, 3, 5, 6, 6)}
NETS = ("base", "a", "r3", "n4")
CUES = ("N", "Q")
REPS = range(3)


def _index(rows):
    expected = {(panel, q, rep, net, cue) for panel, parents in PARENTS.items()
                for q, rep, net, cue in product(range(len(parents)), REPS, NETS, CUES)}
    indexed = {}
    for row in rows:
        panel, q, rep, net, cue = key = tuple(row[k] for k in ("panel", "q", "rep", "net", "cue"))
        if type(q) is not int or type(rep) is not int or key not in expected:
            raise ValueError(f"duplicate or unexpected row {key}")
        expected.remove(key)
        parent = PARENTS[panel][q]
        if type(row.get("parent", parent)) is not int or row.get("parent", parent) != parent:
            raise ValueError(f"inconsistent parent for {key}")
        win, early, steps, rescue = (row[k] for k in ("win", "win24", "steps", "rescue"))
        if (any(type(x) is not int for x in (win, early, steps, rescue))
                or win not in (0, 1) or early != int(win and steps <= 24)
                or not win <= steps <= (50 if panel == "A" else 6) or rescue < 0):
            raise ValueError(f"invalid counts for {key}")
        indexed[key] = row
    if expected:
        raise ValueError(f"missing {len(expected)} paired rows")
    return indexed


def _panel(index, panel, field):
    parents = PARENTS[panel]
    positions = list(product(range(len(parents)), REPS))
    parent_ids = sorted(set(parents))
    n = len(positions)

    def totals(values):
        by_rep = [0] * 3
        by_parent = {str(p): 0 for p in parent_ids}
        for (q, rep), x in zip(positions, values, strict=True):
            by_rep[rep] += x
            by_parent[str(parents[q])] += x
        return dict(by_rep=by_rep, by_parent=by_parent)

    def diff(after, before):
        return [x-y for x, y in zip(after, before, strict=True)]

    def contrast(after, before):
        # For gap_change the two vectors take values -1, 0, 1. One matched
        # episode can contribute two units to net, but only one sign vote.
        ds = diff(after, before)
        detail = totals(ds)
        ps = list(detail["by_parent"].values())
        matrix = Counter(f"{x}->{y}" for x, y in zip(before, after, strict=True))
        return dict(net=sum(ds), delta_pp=100*sum(ds)/n, transitions=dict(sorted(matrix.items())),
                    positive=sum(x > 0 for x in ds), negative=sum(x < 0 for x in ds),
                    positive_reps=sum(x > 0 for x in detail["by_rep"]),
                    parent_wins=sum(x > 0 for x in ps), parent_losses=sum(x < 0 for x in ps),
                    parent_net=sum((x > 0)-(x < 0) for x in ps), **detail)

    scores, outcomes, gaps, gap_values = {}, {}, {}, {}
    for net in NETS:
        scores[net], outcomes[net] = {}, {}
        for cue in CUES:
            rows = [index[panel, q, rep, net, cue] for q, rep in positions]
            bits = outcomes[net][cue] = [r[field] for r in rows]
            cell = scores[net][cue] = dict(n=n, wins=sum(bits), rate=sum(bits)/n, **totals(bits))
            if field == "win":
                cell.update(steps=sum(r["steps"] for r in rows), rescue=sum(r["rescue"] for r in rows),
                            rescued_episodes=sum(r["rescue"] > 0 for r in rows))
        x = outcomes[net]
        gaps[net] = contrast(x["Q"], x["N"])
        gap_values[net] = diff(x["Q"], x["N"])

    changes = {}
    for cue in CUES:
        b, a, r, end = (outcomes[k][cue] for k in NETS)
        changes[cue] = dict(acquisition=contrast(a, b), a_to_r3=contrast(r, a),
                            r3_to_n4=contrast(end, r), a_to_n4=contrast(end, a),
                            loss=sum(a)-sum(end))
    gap_change = contrast(gap_values["n4"], gap_values["a"])
    if changes["N"]["loss"] != changes["Q"]["loss"] + gap_change["net"]:
        raise ValueError("inconsistent paired decomposition")
    return dict(n=n, states=len(parents), parents=len(parent_ids),
                parent_trials=totals([1]*n)["by_parent"], scores=scores,
                changes=changes, gaps=gaps, gap_change=gap_change)


def analyze(rows):
    """Report chronological transitions. Loss has the opposite sign to a_to_n4."""
    index = _index(rows)
    a = _panel(index, "A", "win")
    old = a["changes"]["N"]

    def passes(c, direction=1):
        return (direction*c["net"] >= 3 and direction*c["parent_net"] >= 2
                and sum(direction*x > 0 for x in c["by_rep"]) >= 2)

    acquisition = passes(old["acquisition"])
    loss = passes(old["a_to_n4"], -1)
    gap = passes(a["gap_change"])
    better_end = a["gaps"]["n4"]["net"] > 0
    criteria = dict(acquisition=acquisition, loss=loss, acquisition_and_loss=acquisition and loss,
                    gap_change=gap, final_Q_better=better_end,
                    recoverable=acquisition and loss and gap and better_end)
    return dict(A=a, A24=_panel(index, "A", "win24"), E=_panel(index, "E", "win"),
                criteria=criteria)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent/"recorded/summary.json"
    data = json.loads(path.read_text())
    summary = analyze(data["rows"])
    if "summary" in data and summary != data["summary"]:
        raise SystemExit("recorded summary differs from paired recomputation")
    print(json.dumps(summary, indent=2, allow_nan=False))
