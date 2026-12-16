"""Stage one reproducible job in an isolated data-root checkout. No automatic launches."""

from pathlib import Path
import json, os, sys, shutil, subprocess, time

src = Path(__file__).resolve().parent
base = Path("trial262")


def copy(files, destination):
    for f in files:
        assert Path(f).name == f
        shutil.copyfile(src / f, destination / f)


def bootstrap(seconds):
    assert 900 < seconds <= 82800
    assert not base.exists()
    assert Path.cwd().stat().st_dev == Path("/data").stat().st_dev
    assert shutil.disk_usage(".").free > 260_000_000_000
    for f in ["env.sh", "trial247/base/config.json", "weights/config.json"]:
        assert Path(f).is_file(), f
    used = int(subprocess.check_output(["du", "-s", "-B1", "."]).split()[0])
    now = int(time.time())
    base.mkdir(mode=0o700)
    for file, value in {"baseline": used, "start": now, "deadline": now + seconds}.items():
        (base / file).write_text(str(value) + "\n")
    for d in ["state", "tmp", "trial64"]:
        Path(d).mkdir(exist_ok=True)
    if not Path("trial64/control.py").exists():
        shutil.copyfile(src.parent / "phase64/control.py", "trial64/control.py")
    copy(
        [
            "PLAN.md",
            "prepare.py",
            "split.py",
            "start.sh",
            "guard.py",
            "verify.py",
            "fit.py",
            "diagnose.py",
            "boost.py",
            "sequence.py",
            "database.py",
            "grade.py",
            "movement.py",
            "observe.py",
            "topic_summary.py",
            "joint_summary.py",
            "planning_summary.py",
            "forecast.py",
            "coverage_probe.py",
            "analyze.py",
        ],
        base,
    )


def stage(n, where=Path(".")):
    spec = json.loads((src / "runs.json").read_text())[str(n)]
    dest = where / f"trial{int(n)}"
    dest.mkdir(mode=0o700)
    copy(spec["files"], dest)
    name = spec["entry"]
    assert name.isidentifier() and (dest / (name + ".py")).is_file()
    (dest / "setup.json").write_text(json.dumps(spec["config"]))
    code = "import " + name + "\n"
    if name != "pilot":
        code += name + ".main()\n"
    (dest / "experiment.py").write_text(code)
    return dest


if __name__ == "__main__":
    os.umask(0o077)
    n = int(sys.argv[1])
    if n == 262:
        bootstrap(int(sys.argv[2]))
    else:
        assert time.time() < int((base / "deadline").read_text()) - 90
        stage(n)
