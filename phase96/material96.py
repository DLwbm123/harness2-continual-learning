from plan96 import ROOT,SEEDS,FEW
from material94 import prepare
import time
import sys


if __name__=="__main__":
    assert sys.argv[1] in ("96","97")
    assert sys.argv[2:] in ([],["replicate"])
    native=sys.argv[1]=="97"
    folder=ROOT/"runs"/("phase"+sys.argv[1])
    folder.mkdir(exist_ok=True,parents=True)
    start=folder/"start"
    if not start.exists():
        start.write_text(str(time.time()))
    if len(sys.argv)==2:
        left=1797159143-float(start.read_text())
        print("budget left",int(left))
        assert left>=(1050 if native else 600)
    prepare(folder,FEW if native else SEEDS)
