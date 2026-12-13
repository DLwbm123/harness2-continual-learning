from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import stage, SEEDS,CUTS,K,D,G,N,rotate,mix,storage

ARMS=("both","relations","discount","local","shift","shuffle","lock","nochange","credit","first")
BINS=(.01,.03,.06,.12,.25,.5)
