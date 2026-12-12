"""Diagnose re-batching and early-versus-late deployment. No parameter selection."""
from measure import HERE,ROOT
from catalog import plans
from analysislib import stats
from collections import Counter
import json


def compare():
    rows=list(map(json.loads,(HERE/"recorded/decisions.jsonl").read_text().splitlines()))[9048:]
    tables=plans(580)
    items=[]
    for row in rows:
        y=row["target"]
        for t,p in enumerate(row["attempts"]):
            def correct(choice):
                return all(m[y]==m[choice] for m in tables[t:t+2])
            route=p["restore_chosen"]
            item={a:correct(p[a]) for a in ("short","restore","random","long")}
            item["batch"]=item["long" if route else "short"]
            item.update(site=y,stratum=0,step=t,called=route,different=route and p["restore"]!=p["long"])
            items.append(item)
    arms=("short","restore","random","long","batch")
    pairs=(("restore","long"),("restore","short"),("restore","random"),("batch","long"))
    def outcome(group):
        return stats(group,arms,pairs,640)
    print("mismatch",Counter((r["restore"],r["batch"]) for r in items if r["different"]))
    for tag,part in (("all",items),("first three",[r for r in items if r["step"]<3]),
                     ("last four",[r for r in items if r["step"]>=3]),
                     ("escalated",[r for r in items if r["called"]]),
                     ("non-escalated",[r for r in items if not r["called"]])):
        s=outcome(part)
        print(tag,len(part),s["correct"],{k:[round(100*f,2) for f in v] for k,v in s["diff"].items()})
    print("omit one timing",[(t,sum(r["restore"]-r["long"] for r in items if r["step"]!=t)) for t in range(7)])
    dev=json.loads((HERE/"recorded/summary.json").read_text())["usage"]
    delta=dev["long"]["seconds"]-dev["restore"]["seconds"]
    print("extra short extraction payback requests",round(dev["long"]["n"]*dev["history"]["seconds"]/delta))
    long_history=sum(p["seconds"] for p in json.loads((ROOT/"phase60"/"recorded"/"summary.json").read_text())["cost"]["parts"][:7])
    print("forward time incl. history",long_history+dev["long"]["seconds"],
          long_history+dev["history"]["seconds"]+dev["restore"]["seconds"])


if __name__=="__main__":
    compare()
