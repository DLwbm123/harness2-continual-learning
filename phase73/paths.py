from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
MODES=("long","short","identity","direction","state","attention","both","other_state","other_attn","mean")
HEADS=("raw","fixed")
ARMS=tuple(a+"_"+b for a in HEADS for b in MODES)


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase64").is_dir() else "trial")+str(i))
