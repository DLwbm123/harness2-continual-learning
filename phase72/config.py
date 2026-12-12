from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SEEDS=tuple(range(720,736))
WORLDS=("clean","mixed")
ARMS=("frozen","vote","global","frequent","shared","anchor","always","single","separate","scope")
BASE=("frozen","vote","global","frequent")
WINDOW=32


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase65").is_dir() else "trial")+str(i))
