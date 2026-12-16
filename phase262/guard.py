"""Run the existing time, free-space and process-group guard with a shared ceiling."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path("trial64").resolve()))
import control

series = Path("trial262")
control.BASE = int((series / "baseline").read_text())
control.LIMIT = control.BASE + 40_000_000_000
assert int((series / "deadline").read_text()) - int((series / "start").read_text()) <= 86_400
assert control.os.environ["GPU_INDEX"] == "7"
sys.exit(control.monitor())
