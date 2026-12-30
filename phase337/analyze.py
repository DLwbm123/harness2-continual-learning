"""Recompute paired whole-task results from anonymous, consistently ordered bits."""
import json
import sys
from pathlib import Path


SIZES = {"A": 8, "E": 12}
INITIAL = ("a", "r3", "k3")
FINALS = ("N", "K", "U", "R", "P", "C", "J")


def _panel(tag, scores):
    """Anonymous positions are one-based within each family, not source IDs."""
    expected = ("A",) if tag in INITIAL else ("A", "E")
    if not isinstance(scores, dict) or set(scores) != set(expected):
        raise ValueError(f"unexpected families for {tag}")
    panel = {}
    for family in expected:
        row = scores[family]
        if (not isinstance(row, list) or len(row) != SIZES[family] or
                any(type(bit) is not int or bit not in (0, 1) for bit in row)):
            raise ValueError(f"invalid or incomplete scores for {tag}/{family}")
        panel[family] = {f"{family}{i}": bit for i, bit in enumerate(row, 1)}
    if tag in FINALS:
        panel["total"] = {**panel["A"], **panel["E"]}
    return panel


def _paired(before, after):
    if before.keys() != after.keys():
        raise ValueError("unmatched item positions")
    gains = [q for q in before if after[q] > before[q]]
    losses = [q for q in before if after[q] < before[q]]
    net = len(gains) - len(losses)
    return dict(n=len(before), win=len(gains), loss=len(losses), net=net,
                tied=len(before)-len(gains)-len(losses),
                delta_pp=100 * net / len(before), gained_items=gains, lost_items=losses)


def _retention(tag, before, after):
    change = _paired(before, after)
    return dict(reference=tag, n=change["n"], before=sum(before.values()),
                after=sum(after.values()), lost=change["loss"], recovered=change["win"],
                lost_items=change["lost_items"], recovered_items=change["gained_items"],
                forgetting=-change["net"], forgetting_pp=-100 * change["net"] / change["n"])


def analyze(scores):
    """All comparisons assume the same item order across checkpoints."""
    if not isinstance(scores, dict) or set(scores) != set(INITIAL + FINALS):
        raise ValueError("expected exactly three initial and seven final checkpoints")
    panels = {tag: _panel(tag, scores[tag]) for tag in INITIAL + FINALS}
    counts = {tag: {f: sum(row.values()) for f, row in panel.items()}
              for tag, panel in panels.items()}
    retention = {}
    pairs = {}
    for tag in FINALS:
        final = panels[tag]
        prior = "k3" if tag == "K" else "r3"
        retention[tag] = {
            "from_a": _retention("a", panels["a"]["A"], final["A"]),
            "from_pre_E": _retention(prior, panels[prior]["A"], final["A"]),
        }
        if tag != "J":
            pairs[tag] = {f: _paired(row, panels["J"][f]) for f, row in final.items()}

    def less(window):
        return all(retention["J"][window]["forgetting"] < retention[tag][window]["forgetting"]
                   for tag in ("N", "K"))

    main = all(pairs[tag]["total"]["net"] > 0 and pairs[tag]["A"]["net"] >= 0
               for tag in ("N", "K"))
    mechanisms = all(pairs[tag]["E"]["net"] > 0 and pairs[tag]["total"]["net"] >= 0
                     for tag in ("R", "P"))
    return dict(n={**SIZES, "total": sum(SIZES.values())}, counts=counts,
                retention=retention, pairs=pairs, main=main,
                less_forgetting=less("from_a"), less_forgetting_pre_E=less("from_pre_E"),
                mechanisms=mechanisms)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "recorded/summary.json"
    record = json.loads(path.read_text())
    summary = analyze(record["scores"])
    if summary != record["summary"]:
        raise SystemExit("recorded and recomputed summaries differ")
    print(json.dumps(summary, indent=2, allow_nan=False))
