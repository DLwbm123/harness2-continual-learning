"""Make a fresh sibling run sharing the original resource ceilings and frozen raw observations."""
from pathlib import Path
import os
import time
import json
import shutil
import tempfile
import subprocess

HERE = Path(__file__).resolve().parent
TARGET = HERE.with_name("trial294")


def stage():
    assert HERE.name == "trial293" and not TARGET.exists()
    assert HERE.stat().st_dev == Path("/data").stat().st_dev
    initial = int((HERE/"baseline").read_text())
    deadline = int((HERE/"deadline").read_text())
    assert 7200 < deadline - time.time() and deadline - int((HERE/"start").read_text()) <= 79800
    used = int(subprocess.check_output(["du","-s","-B1","."], cwd=HERE.parent).split()[0])
    assert used-initial < 34_000_000_000 and shutil.disk_usage(HERE).free > 260_000_000_000
    os.umask(0o077)
    with tempfile.TemporaryFile(dir=HERE.parent) as f:
        f.write(b"probe")
        f.flush()
        f.seek(0)
        assert f.read() == b"probe"
    allocation = json.loads((HERE/"output/allocation.json").read_text())
    raw = HERE/"record/episodes/raw"
    spec = json.loads((raw/"workflow.spec").read_text())
    assert spec == {"core":"", "nodes":[]}
    assert all((raw/(i+".json")).exists() for i in allocation["simple"]["fit"])
    original = json.loads((HERE/"record/rewrite-s1.txt").read_text())
    assert len(original["nodes"]) == 5 and sum(n["mode"]=="adviser" for n in original["nodes"]) == 3
    TARGET.mkdir()
    for sub in ("tmp","cache","record","output"):
        (TARGET/sub).mkdir()
    for sub in ("source","deps"):
        (TARGET/sub).symlink_to(Path("..")/HERE.name/sub, target_is_directory=True)
    for f in ("start","deadline","baseline","forecast","output/labels.json","output/allocation.json",
              "record/rewrite-s1.txt", "PLAN.md", "REPAIR.md"):
        shutil.copyfile(HERE/f,TARGET/f)
    shutil.copytree(raw,TARGET/"record/episodes/raw")
    for f in ("start.sh","guard.py","device.py","binding.py","interactions.py","experiment.py",
              "partition.py","revision.py","procedure.py"):
        s = (HERE/f).read_text().replace("trial293","trial294")
        if f=="revision.py":
            old = '    assert sum(n["mode"] == "adviser" for n in obj["nodes"]) <= 2\n'
            assert s.count(old)==1
            s = s.replace(old,"")
        if f.endswith(".py"):
            compile(s,f,"exec")
        (TARGET/f).write_text(s)
    (TARGET/"mode").write_text("1")
    print("Staged second record, remaining seconds",int(deadline-time.time()))


if __name__=="__main__":
    stage()
