"""Re-use the process group and storage checks for a fresh, shared budget."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'trial64'))
import control
control.BASE=int((Path('trial210')/'baseline').read_text())
control.LIMIT=control.BASE+12_000_000_000
sys.exit(control.monitor())
