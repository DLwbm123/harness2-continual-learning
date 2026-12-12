"""The primary algorithm only consumes ordered prefixes, then closed receipts."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase84").is_dir() else "trial")+str(i))


sys.path.insert(1,str(stage(84)))
from plan84 import ARMS as PREVIOUS,SCENES,SEEDS
EXTRA=("initial","every","mass","weighted","oldwrite","union")
ARMS=PREVIOUS+EXTRA
COVER=.8
