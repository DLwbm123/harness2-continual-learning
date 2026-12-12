from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
if (ROOT/"phase72").is_dir():
    sys.path.insert(0,str(ROOT/"phase72"))
from config import WORLDS,SEEDS,ARMS,stage


def prerequisite():
    previous=json.loads((stage(70)/"recorded"/"summary.json").read_text())
    now=json.loads((stage(75)/"recorded"/"summary.json").read_text())
    assert not previous["passed"]["fidelity"] and now["passed"]["arrival_token"]
    assert all(min(r["arrival_token"].values())/9048>=.99 for r in now["agreement"].values())


if __name__=="__main__":
    from prepare import make,labels
    import time
    prerequisite()
    d=ROOT/"runs"/HERE.name
    d.mkdir(parents=True,exist_ok=True)
    if not (d/"start").exists():
        (d/"start").write_text(str(time.time()))
    y=labels()
    data=[[make(y,i,w)[0] for i in SEEDS] for w in WORLDS]
    f=d/"inputs.json"
    f.write_text(json.dumps(data,separators=(",",":"))+"\n")
    print([len(v) for v in data],f.stat().st_size)
