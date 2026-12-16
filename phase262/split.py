"""Construct a custom learning stream strictly inside the public development release."""

from pathlib import Path
from collections import defaultdict
import json, re, os, random, zipfile, io, shutil, sqlite3

root = Path("trial262")


def key(s):
    return re.sub(
        r"\W+", " ", re.sub(r'["“][^"”]+["”]|\b\d+(\.\d+)?\b', " VALUE ", s.lower())
    ).strip()


def split(rows):
    # Group repeated surface patterns, select at most one row per pattern.
    tasks = defaultdict(dict)
    for r in rows:
        db = r["db_id"]
        assert re.fullmatch("[a-z0-9_]+", db)
        tasks[db].setdefault(
            key(r["question"]),
            dict(i=r["question_id"], q=r["question"], hint=r.get("evidence") or ""),
        )
    assert len(tasks) == 11
    result = {}
    for db, g in sorted(tasks.items()):
        a = list(g.values())
        random.Random("262/" + db).shuffle(a)
        assert len(a) >= 48, (db, len(a))
        result[db] = {"learn": a[:12], "calibrate": a[12:20], "dev": a[20:40], "reserve": a[40:]}
        print(db, len(a))
    assert len(set(r["i"] for v in result.values() for g in v.values() for r in g)) == sum(
        len(v) for v in tasks.values()
    )
    return result


def prepare():
    os.umask(0o077)
    assert shutil.disk_usage(root).free > 257_000_000_000
    out = root / "db"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(root / "dev.zip") as z:
        groups = split(json.loads(z.read("dev_20240627/dev.json")))
        with zipfile.ZipFile(io.BytesIO(z.read("dev_20240627/dev_databases.zip"))) as nested:
            assert (
                sum(m.file_size for m in nested.infolist() if m.filename.endswith(".sqlite"))
                < 2_500_000_000
            )
            for db in groups:
                path = out / (db + ".sqlite")
                info = nested.getinfo(f"dev_databases/{db}/{db}.sqlite")
                if not path.exists():
                    with nested.open(info) as src, path.with_suffix(".part").open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 20)
                    path.with_suffix(".part").replace(path)
                    path.chmod(0o400)
                assert path.stat().st_size == info.file_size
                con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
                assert (
                    con.execute("SELECT COUNT(*) FROM sqlite_schema WHERE type='table'").fetchone()[
                        0
                    ]
                    > 0
                )
                con.close()
    for tag in ["learn", "calibrate", "dev", "reserve"]:
        (root / (tag + ".json")).write_text(json.dumps({k: v[tag] for k, v in groups.items()}))
    print("prepared", len(groups), flush=True)


if __name__ == "__main__":
    prepare()
