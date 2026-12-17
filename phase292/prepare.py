"""Observer only. Export supervised train and unlabeled evaluation inputs, retain keys locally."""

import json
from pathlib import Path
import os
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
out = root / "runs" / "phase292"
out.mkdir(exist_ok=True, mode=0o700)
os.umask(0o077)
selection = json.loads((out / "selection.json").read_text())
assert selection["revision"] == "91c6572c454088bf71b679ad90aa8dffcd0d5868"
assert selection["subjects"] == ["Anatomy", "Biochemistry", "Dental"]
cols = ["question", "opa", "opb", "opc", "opd"]
table = pq.read_table(
    root / "runs" / "phase112" / "train.parquet",
    columns=cols + ["subject_name", "choice_type", "cop"],
)
info = json.loads(table.schema.metadata[b"huggingface"])
assert info["info"]["features"]["cop"]["names"] == list("abcd")
ids = set()
for i, subject in enumerate(selection["subjects"]):
    for role, filename, n in [("generation_pool", "train", 1000), ("held_out", "eval", 320)]:
        indices = selection["sample_ids"][subject][role]
        assert len(indices) == len(set(indices)) == n and not ids.intersection(indices)
        ids.update(indices)
        batch = table.take(indices).to_pylist()
        assert all(
            x["subject_name"] == subject and x["choice_type"] == "single" and x["cop"] in range(4)
            for x in batch
        )
        rows = [{"x": [" ".join((v[k] or "").split()) for k in cols]} for v in batch]
        if filename == "train":
            for r, v in zip(rows, batch):
                r["y"] = v["cop"]
        else:
            assert all(set(r) == {"x"} for r in rows)
            (out / f"key{i}.json").write_text(json.dumps([v["cop"] for v in batch]))
        (out / f"{filename}{i}.json").write_text(json.dumps(rows, ensure_ascii=False))
        print(i, filename, len(rows), list(rows[0]))
assert len(ids) == 3960
