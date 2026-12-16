"""Bounded setup for two development streams. Run from the staging root."""

from pathlib import Path
import os, sys, json, shutil, time, zipfile
from urllib.request import urlopen

root = Path(__file__).parent
lib = root / "lib"


def fetch(name, url, limit):
    p = root / name
    if p.exists():
        assert 0 < p.stat().st_size <= limit
        return p
    assert url.startswith(
        ("https://files.pythonhosted.org/", "https://bird-bench.oss-cn-beijing.aliyuncs.com/")
    )
    with urlopen(url, timeout=40) as r, p.with_suffix(".part").open("wb") as out:
        n = int(r.headers["Content-Length"])
        assert 0 < n <= limit
        while out.tell() < n:
            assert time.time() < int((root / "deadline").read_text()) - 90
            chunk = r.read(min(2**20, n - out.tell()))
            if not chunk:
                raise EOFError()
            out.write(chunk)
        assert out.tell() == n
    p.with_suffix(".part").replace(p)
    return p


def wheels():
    lib.mkdir(exist_ok=True)
    for index, (name, version) in enumerate(
        [("scienceworld", "1.2.3"), ("py4j", "0.10.9.9"), ("jdk4py", "17.0.9.2")]
    ):
        with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=15) as f:
            data = json.load(f)
        items = [
            i
            for i in data["urls"]
            if i["filename"].endswith("any.whl")
            or (
                "manylinux" in i["filename"]
                and "x86_64" in i["filename"]
                and i["filename"].endswith(".whl")
            )
        ]
        item = items[0]
        p = fetch(f"w{index}.whl", item["url"], 125000000)
        with zipfile.ZipFile(p) as z:
            assert sum(a.file_size for a in z.infolist()) < 300000000
            for x in z.infolist():
                if Path(x.filename).is_absolute() or ".." in Path(x.filename).parts:
                    raise ValueError
                out = Path(z.extract(x, lib))
                if out.name == "java":
                    out.chmod(0o700)
        print(index, item["filename"], p.stat().st_size, flush=True)


def databases():
    p = fetch("dev.zip", "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip", 450000000)
    with zipfile.ZipFile(p) as z:
        print([(e.filename, e.file_size) for e in z.infolist()[:18]], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    assert shutil.disk_usage(root).free > 260_000_000_000
    (wheels if sys.argv[1] == "1" else databases)()
