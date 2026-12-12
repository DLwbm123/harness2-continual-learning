from pathlib import Path
import sys
import random
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LIMITED=("keep","rewrite","scalar","joint","single")
ARMS=("all",*LIMITED)
SEEDS=tuple(range(800,808))
WORLDS=("bank","moving")
SIZE={"bank":9048,"moving":14972}


def stage(i):
    return ROOT/(("phase" if (ROOT/"phase74").is_dir() else "trial")+str(i))


def corpus(seed):
    assert seed in SEEDS
    return WORLDS[int(seed>=804)]


def stream(seed):
    n=SIZE[corpus(seed)]
    items=list(range(n))
    random.Random(seed+10000).shuffle(items)
    return [items[t*n//7:(t+1)*n//7] for t in range(7)]
