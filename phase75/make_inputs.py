from design import ROOT,HERE,CASES
from material import make,labels
import time
import json


def main():
    d=ROOT/"runs"/HERE.name
    d.mkdir(parents=True,exist_ok=True)
    if not (d/"start").exists():
        (d/"start").write_text(str(time.time()))
    y=labels()
    data=[make(y,*c) for c in CASES]
    f=d/"inputs.json"
    f.write_text(json.dumps(data,separators=(",",":"))+"\n")
    print(len(data),f.stat().st_size)


if __name__=="__main__":
    main()
