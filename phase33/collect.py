from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"phase32"))
import collect

if __name__=="__main__":
    collect.main(Path(sys.argv[1]),year=2025,seed=933)
