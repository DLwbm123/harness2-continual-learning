from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import K,G,N,D,stage,CUTS,rotate,mix,storage
SEEDS=tuple(range(1040,1050))
ARMS=("learned","fixed","broken","name_hard","name_soft","previous")
RESET=("learned","fixed","broken")
