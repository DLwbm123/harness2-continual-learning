from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/"phase94"))
from measure94 import analyze,save_or_check


if __name__=="__main__":
    save_or_check(HERE,lambda rows,cost:analyze(rows,cost,True))
