from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase101" if (ROOT/"phase101").is_dir() else "trial101")))
from plan101 import K,G,D,N,stage,CUTS,rotate,mix,storage
sys.path.extend(str(stage(i)) for i in (103,104))
SEEDS=tuple(range(1050,1060))
LEVELS=(1,3,9)
ARMS=("credit","both","relations","discount","local","learned","fixed","broken",
      "new_learned","new_fixed","new_broken")


def itinerary(library, target, distinct):
    assert distinct in LEVELS
    prior=[]
    for distance in range(distinct,0,-1):
        position=(target-distance)%G
        prior.extend(library[position][j] for j in reversed(range(9//distinct)))
    assert len(prior)==9
    return prior+[library[target][0]]
