from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
POINTS=(0,3,6)
RANK=96
MODES=("long","short","state","attention","means","mean_state","mean_attention",
       "position","predict","direct","early")
HEADS=("raw","fixed")
PAIRS=tuple(("predict",a) for a in MODES if a!="predict")


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase64").is_dir() else "trial")+str(i))
