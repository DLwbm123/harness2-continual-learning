"""Illustrate an actual two-token comparison. No raw tokens or simulator answers exported."""

from collections import Counter
from pathlib import Path
import json
import sys

import torch
from tokenizers import Tokenizer
from boost import groups
from confirm import orders
from records import scenes


def category(tok, i):
    s = tok.decode([i]).strip().lower()
    if s.startswith("focus"):
        return "choose"
    if s in ("go", "teleport", "tele"):
        return "move"
    return "other"


def effect(state, r):
    b, a = r["neg"], r["pos"]
    if b not in state:
        return None
    alternatives, w = state[b]
    if a not in alternatives:
        return None
    support = float((r["x"] @ w)[alternatives.index(a)])
    bonus = min(22.0, min(1.5, max(0.0, support)) * (r["gap"] + 0.65))
    return dict(
        support=round(support, 5),
        bonus=round(bonus, 5),
        margin=round(bonus - r["gap"], 5),
        alternatives=len(alternatives),
    )


def trace(root):
    assert (root / "exit1").read_text().strip() == "0"
    data = torch.load(root / "data.pt", weights_only=True, map_location="cpu")
    tok = Tokenizer.from_file("trial247/base/tokenizer.json")
    bank = [r for block in scenes(Path("trial267")).values() for r in block]
    starts = [r for r in data if r["position"] == 0]
    keys = sorted({r["task"] for r in data})
    count = Counter()
    items = []
    for i, (r, example) in enumerate(zip(starts, bank, strict=True)):
        assert example["task"] == r["task"]
        assert tok.encode(example["label"], add_special_tokens=False).ids[0] == r["pos"]
        if r["pos"] == r["neg"]:
            continue
        count["first_token_conflicts"] += 1
        if category(tok, r["neg"]) != "choose" or category(tok, r["pos"]) != "move":
            continue
        assert example["label"].startswith(("go to ", "teleport to "))
        count["choose_to_move"] += 1
        other = [k for k in keys if k != r["task"]]
        value = effect(groups(data, other, "cpu", False), r)
        if value and value["margin"] > 0:
            items.append((r["gap"], r["task"], i, value))
    count["reversed_pair"] = len(items)
    gap, name, j, values = sorted(items)[len(items) // 2]
    weighted = [
        effect(groups(data, [k for k in seq if k != name], "cpu", True), starts[j])
        for seq in orders(keys)
    ]
    return dict(counts=count, task=name, gap=gap, context=values, weighted=weighted)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(trace(Path(sys.argv[1])), indent=2))
