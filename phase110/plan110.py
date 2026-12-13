from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import stage,N,D,G,K,mix,storage,rotate
sys.path.extend(str(stage(i)) for i in (108,104,106,107,102))
SEEDS=tuple(range(1100,1110))
ORDERS=("long","short","mixed")
ARMS=("guard_long","guard_short","guard_mixed","always_long","always_short","always_mixed","global")
