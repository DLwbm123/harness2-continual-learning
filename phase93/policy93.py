"""Decision thresholds are independent of the unobserved time of a real task switch."""
from pathlib import Path
import sys
import importlib.util

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def stage(n):
    return ROOT/(("phase" if (ROOT/"phase88").is_dir() else "trial")+str(n))


sys.path.insert(1,str(stage(88)))
from plan88 import STEPS,SEEDS as PRIOR
SEEDS=PRIOR[:3]
LENGTHS=(48,12,3,1)
ARMS=("frozen","all","adaptive","raw","either","both","global_check")


def older(file):
    spec=importlib.util.spec_from_file_location("prior88_"+file,stage(88)/(file+".py"))
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def conflict(hist,code,mask):
    inside=outside=0.
    for j,h in enumerate(hist):
        p=(h[code]+.5)/(sum(h)+.5*len(h))
        if mask&(1<<j):
            inside=max(inside,p)
        else:
            outside=max(outside,p)
    assert inside>0.
    return outside>9*inside
