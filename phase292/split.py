"""Reconstruct the preselected row indices without access to answer columns or old runs."""

from collections import defaultdict
from pathlib import Path
import json
import os
import sys
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "phase112"))
from design import DIR, REV, SUBJECTS, shuffle
from prepare import Unique, COLS, valid


def select():
    # Phase112 starts with validation. Retain the fourth subject in deduplication.
    seen = Unique()
    records = defaultdict(list)
    for part in ("validation", "train"):
        table = pq.read_table(
            DIR / (part + ".parquet"), columns=COLS + ["subject_name", "choice_type"]
        )
        offset = 0
        for batch in table.to_batches(max_chunksize=2048):
            for index, row in enumerate(batch.to_pylist(), offset):
                subject = row["subject_name"]
                if subject not in SUBJECTS or row["choice_type"] != "single":
                    continue
                values = [" ".join((row[k] or "").split()) for k in COLS]
                if valid(values) and seen.accept(values[0]) and part == "train":
                    records[subject].append(index)
            offset += batch.num_rows
        assert offset == table.num_rows
    selected = {}
    all_ids = set()
    for j, subject in enumerate(SUBJECTS[:3]):
        rows = records[subject]
        assert len(rows) == (7174, 4456, 5102)[j]
        # The first 1216 rows were used in phase112, the next 1408 and 512 in phase114.
        seq = shuffle(len(rows), 112307 + 1000 * j + 1216)
        offset = 1216 + 1408 + 512
        ids = [rows[i] for i in seq[offset : offset + 1320]]
        assert len(set(ids)) == 1320 and not all_ids.intersection(ids)
        all_ids.update(ids)
        selected[subject] = dict(generation_pool=ids[:1000], held_out=ids[1000:])
    return dict(revision=REV, subjects=list(SUBJECTS[:3]), sample_ids=selected)


if __name__ == "__main__":
    os.umask(0o077)
    out = root / "runs" / "phase292"
    out.mkdir(exist_ok=True)
    result = select()
    prior = root / "runs" / "protocol-20261217" / "candidate_ids.json"
    if prior.exists():
        assert result["sample_ids"] == json.loads(prior.read_text())["sample_ids"]
    (out / "selection.json").write_text(json.dumps(result))
    print("Selected three disjoint sets of 1000 training and 320 evaluation questions.")
