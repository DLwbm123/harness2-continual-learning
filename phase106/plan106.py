from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import stage,N,D,G,K,CUTS,mix,rotate,storage
sys.path.insert(1,str(stage(104)))
SEEDS=tuple(range(1060,1070))
ARMS=("auto","fixed","broken","global","last16","one","short","mixed")
ROUTES=("auto","last16","one","short","mixed")
