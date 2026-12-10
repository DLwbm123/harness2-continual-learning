"""Replay the frozen DOM helper on the published inputs."""
import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
recorded = root / "recorded"
expected = json.loads((recorded / "helper_replay.json").read_text())
helper = root / "harnesses" / "dom1" / "scripts" / "summarize.py"
for case, reference in expected.items():
    ledger = recorded / "inputs" / case / "ledger.csv"
    answer = subprocess.check_output([sys.executable, str(helper), str(ledger)], text=True).strip()
    if answer != reference:
        raise SystemExit(f"{case}: got {answer!r}, expected {reference!r}")
    print(f"{case}: {answer}")
