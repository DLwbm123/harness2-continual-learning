from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEEDS=tuple(range(840,848))
SCENES=("pure","pair","three")
ARMS=("frozen","global","old_shared","old_local","shared","pooled","dominant",
      "fixed","unmasked","unsplit","mixture")
BRANCH=("mixture","unmasked","unsplit")
THRESHOLD=.75


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase76").is_dir() else "trial")+str(i))


sys.path.insert(1,str(stage(76)))
