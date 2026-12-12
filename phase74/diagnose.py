"""Decompose events that can still affect a subsequent delivery. No hidden gold is read here."""
from pathlib import Path
from collections import Counter
import json
from statistics import mean


def diagnose(d):
    out=Counter()
    for row in d["quality"][:-1]:
        out.update(row)
    quality={}
    for k in ("fix","harm","neutral"):
        quality[k]=dict(n=out[k],average=out["mass_"+k]/out[k],
                        high=out["adopted_"+k],fraction=out["adopted_"+k]/out[k])
    by_order={}
    for arm in d["summary"]["joint"]["correct"]:
        runs=[s["correct"]["joint"]-s["correct"][arm] for s in d["series"]]
        by_order[arm]=dict(won=sum(z>0 for z in runs),tied=runs.count(0),average=mean(runs),
                           minimum=min(runs),maximum=max(runs))
    errors=[s["detail"]["check"] for runs in d["cost"]["updates"] for s in runs if s["detail"]]
    return dict(events=out["moves"],quality=quality,orders=by_order,largest_error=max(errors))


if __name__=="__main__":
    path=Path(__file__).resolve().parent/"recorded"/"summary.json"
    print(json.dumps(diagnose(json.loads(path.read_text())),indent=2))
