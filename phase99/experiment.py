from pathlib import Path
import sys
import runpy
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase98" if (ROOT/"phase98").is_dir() else "trial98")))
from plan98 import stage
from rebalance98 import run
from online import Job,ALPHABET
Native=runpy.run_path(str(stage(95)/"experiment.py"))["Native"]


if __name__=="__main__":
    run(HERE,Job(HERE,ALPHABET),Native)
