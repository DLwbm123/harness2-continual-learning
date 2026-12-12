from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase70").is_dir() else "trial")+str(i))


CASES=((650,650),(716,1716))
CONDITIONS=("original","original_token","arrival","arrival_token")
sys.path.insert(0,str(stage(70)))
from sequence import ARMS
