from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SCENES=("solo","pair","overlap")
SEEDS=(870,871,872)
N=14972
D=2984
K=150
TRACK=("immediate","later","end")


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase86").is_dir() else "trial")+str(i))


sys.path.insert(1,str(stage(86)))
from plan86 import EXTRA,COVER

BASE=("frozen","old_local","mixture","shared","pooled","nearest","prior")
ARMS=BASE+EXTRA


def probes(scene,seed,t):
    if scene=="overlap" or seed!=SEEDS[0]:
        return []
    if t<9:
        return [(0,t)]
    if t==9:
        return [(0,t)]+[(1,j) for j in range(9)]
    if t==29:
        return [(2,j) for j in range(10)]
    return []
