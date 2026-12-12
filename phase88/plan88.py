from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SCENES=("whole","short","fast","iid")
STEPS=(0.,*(2.**(-j) for j in range(10)))
READS=("history","reset","one","prior","posterior","fixed","adaptive")
ARMS=("frozen","shared","all",*READS[:-1],"initial","adaptive")
FIXED=1/32


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase86").is_dir() else "trial")+str(i))


sys.path.insert(1,str(stage(86)))
from plan86 import SEEDS,COVER
