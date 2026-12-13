from pathlib import Path
import sys
import runpy
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase96" if (ROOT/"phase96").is_dir() else "trial96")))
from plan96 import stage
from transfer96 import run
from online import Job,ALPHABET
Native=runpy.run_path(str(stage(95)/"experiment.py"))["Native"]


if __name__=="__main__":
    run(HERE,Job(HERE,ALPHABET),Native)
