from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEEDS=tuple(range(740,752))
POLICIES=("all","original","rewrite","soft","joint")
SAME=("scalar","separate","all_on","all_off","shuffle")
ARMS=(*POLICIES,*SAME)


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase68").is_dir() else "trial")+str(i))


sys.path.insert(0,str(stage(68)))
from scheme import sequence
