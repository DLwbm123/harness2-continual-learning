from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import stage,N,D,G,K,mix,rotate,storage
sys.path.insert(1,str(stage(108)))
from plan108 import prefixes,POINTS,B,STEP
OLD=tuple(range(1070,1080))
FRESH=tuple(range(1110,1140))
SEEDS=OLD+FRESH


def inspect_at(rep,h,t):
    # Exactly one complete batch per domain in the first rotation of each repetition.
    return (rep*G+h)%B==t
