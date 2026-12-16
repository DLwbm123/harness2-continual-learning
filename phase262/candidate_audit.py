"""Post-collection audit. Export only aggregates of proposed first-token changes."""

from collections import Counter
from pathlib import Path
import json, sys
import torch
from transformers import AutoTokenizer


def audit(root, tok):
    assert (root / "exit1").read_text().strip() == "0"
    info = json.loads((root / "complete.json").read_text())
    bank = torch.load(root / "points.pt", map_location="cpu", weights_only=True)
    assert len(bank["edits"]) == info["total"]["edits"]
    sample = Counter(bank["edits"][i]["task"] for i in bank["random"])
    yes = Counter(bank["edits"][i]["task"] for i in bank["verified"])
    assert yes == sample
    word = lambda i: tok.decode([i], clean_up_tokenization_spaces=False).strip().lower()
    out = {}
    for group, ids in [
        ("all", range(len(bank["edits"]))),
        ("random", bank["random"]),
        ("effect", bank["verified"]),
    ]:
        rows = [bank["edits"][i] for i in ids]
        first = [r for r in rows if r["position"] == 0]
        n = Counter(word(r["neg"]) for r in first)
        a = Counter(word(r["pos"]) for r in first)
        out[group] = dict(
            count=len(rows),
            first=len(first),
            types=len({r["task"] for r in rows}),
            from_focus=n["focus"],
            to_task=a["task"],
            to_reset=a["reset"],
            to_move=a["move"],
            to_pick=a["pick"],
            blank=a[""],
            pairs=len({(r["neg"], r["pos"]) for r in rows}),
        )
    assert len(bank["verified"]) == info["gate"]["count"]
    return out


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("trial247/base", local_files_only=True)
    print(json.dumps([audit(Path(s), tokenizer) for s in sys.argv[1:]], indent=2))
