"""Guard a serial sequence with one original allocation and one deadline."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("trial64").resolve()))
import control
control.BASE=int(Path("trial245/baseline").read_text())
control.LIMIT=control.BASE+12_000_000_000
sys.exit(control.monitor())
