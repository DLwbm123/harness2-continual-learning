from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORLDS=("bank","domain","moving")
CORE=("frozen","vote","long","uniform","own","mimic","anchor","short")
ARMS=(*CORE,"fixed","random","paired")


def stage(n):
    return ROOT/(("phase" if (ROOT/"phase77").is_dir() else "trial")+str(n))


def selection(gaps,q,rng):
    assert q in (0,1,2,3,4)
    n=len(gaps)
    order=sorted(range(n),key=lambda i:gaps[i])
    return dict(fixed=sorted(order[:n//5]),random=sorted(rng.sample(range(n),n//5)),
                paired=sorted(order[:n*q//20]))


sys.path.append(str(stage(77)))
