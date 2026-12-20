"""Use the project's fail-closed budget/lock and also guard the incremental directory."""

import sys, time, subprocess, json
from pathlib import Path

sys.path.insert(0, str(Path("trial300").resolve()))
import control

here = Path("trial300")
control.BASE = int((here / "baseline").read_text())
control.LIMIT = control.BASE + 40_000_000_000
assert 0 < int((here / "deadline").read_text()) - int((here / "start").read_text()) <= 14400
assert control.os.environ["GPU_INDEX"] == "4"
old_usage = control.usage


def guarded():
    current = old_usage()
    size = int(subprocess.check_output(["du", "-s", "-B1", str(here)]).split()[0])
    with (here / "increment.jsonl").open("a") as f:
        f.write(json.dumps(dict(at=time.time(), bytes=size)) + "\n")
    assert size < 40_000_000_000
    return current


control.usage = guarded
sys.exit(control.monitor())
