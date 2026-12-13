"""Protocol constants shared by the simulator and the separate scoring side."""
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
N, D, K, G = 14972, 2984, 150, 10
CUTS = (0, 8, 32, 128)
SEEDS = tuple(range(1010, 1020))
ARMS = ("credit", "first", "full")


def stage(i):
    return ROOT / (("phase" if (ROOT / "phase69").is_dir() else "trial") + str(i))


def rotate(seq, r):
    return seq[r:] + seq[:r]


def mix(seed):
    return random.Random(seed).sample(range(G), G)


def native_subset(t):
    return random.Random(40000 + t).sample(range(D), 64)


def storage(path):
    path.mkdir(exist_ok=True, parents=True)
    return path

