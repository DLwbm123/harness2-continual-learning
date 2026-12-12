from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEEDS=tuple(range(700,716))
ARMS=("frozen","vote","full","anchor","mutual","switch","adaptive","median")
CASES=((650,650),)+tuple((i,1000+i) for i in SEEDS)


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase65").is_dir() else "trial")+str(i))
