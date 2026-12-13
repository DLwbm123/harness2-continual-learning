from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import stage,N,D,G,K,mix,storage
sys.path.extend(str(stage(i)) for i in (108,105))
from plan108 import spread,prefixes,POINTS,B,STEP
from plan105 import itinerary,LEVELS
SEEDS=tuple(range(1090,1100))
