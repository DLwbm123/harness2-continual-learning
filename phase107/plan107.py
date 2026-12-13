from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import stage,N,D,G,K,CUTS,mix,rotate,storage
sys.path.extend(str(stage(i)) for i in (102,104,106))
from plan102 import PER
SEEDS=tuple(range(1070,1080))
ARMS=("last16","fixed","broken","global","short","mixed","one")
