"""Bind the existing resource monitor to this series, without altering old budgets."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path.cwd()/'trial64'))
import control
control.BASE=47_727_816_704
control.LIMIT=control.BASE+12_000_000_000
sys.exit(control.monitor())
