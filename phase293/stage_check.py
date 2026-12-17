"""Stage the evaluation-only record after all workflow selection is complete."""
import shutil
from pathlib import Path
import os
import subprocess
import tempfile
import time
import json


def stage(ref=294):
    base=Path(__file__).resolve().parent
    assert base.name=="trial293" and ref in {294,295}
    prev=base.with_name(f"trial{ref}")
    out=base.with_name("trial296")
    assert not out.exists() and prev.stat().st_dev==Path("/data").stat().st_dev
    assert json.loads((prev/"output/done1.json").read_text())["complete"]
    states=[json.loads((prev/"output"/(key+"-simple.json")).read_text())["state"]
            for key in ("seed","vanilla","protected")]
    assert len(set(states))>1
    baseline=int((base/"baseline").read_text())
    delta=int(subprocess.check_output(["du","-s","-B1","."],cwd=base.parent).split()[0])-baseline
    deadline=int((base/"deadline").read_text())
    assert delta<34_000_000_000 and shutil.disk_usage(prev).free>260_000_000_000
    assert time.time()+600<deadline<=int((base/"start").read_text())+79800
    os.umask(0o077)
    with tempfile.TemporaryFile(dir=base.parent) as f:
        f.write(b"probe")
        f.flush()
        f.seek(0)
        assert f.read()==b"probe"
    out.mkdir()
    for sub in ("tmp","cache","record","output"):
        (out/sub).mkdir()
    for sub in ("deps","source"):
        (out/sub).symlink_to(Path("..")/base.name/sub,target_is_directory=True)
    for f in ("baseline","deadline","forecast","start","OPENING.md","binding.py","device.py","interactions.py"):
        shutil.copyfile(base/f,out/f)
    for f in ("start.sh","guard.py"):
        (out/f).write_text((base/f).read_text().replace("trial293","trial296"))
    shutil.copyfile(base/"opening.py",out/"experiment.py")
    (out/"reference").write_text(str(ref))
    (out/"mode").write_text("1")
    print("Ready to check",states,"remaining seconds",int(deadline-time.time()))


if __name__=="__main__":
    stage()
