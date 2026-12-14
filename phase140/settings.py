"""Frozen sizes and neutral control for repeated draws."""
import numpy as np
FRESH=(14,14,12,12,11,9,9,8)
PRIOR=(37,28,23,21,21,20,18,16,70)
SAME=(64,64,16,9,32)
OLD=(32,32,32,32,32,24,24,16)
NAMES=("base","draw","rp","gt")
DRAWS=4

def priority(c,j,s):
    rng=np.random.default_rng(140000+1000*c+10*j+s)
    return np.stack([rng.permutation(8) for _ in range(DRAWS+1)])
