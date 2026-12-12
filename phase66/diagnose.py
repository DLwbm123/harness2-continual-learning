"""Effects among edited and enabled suggestions, keyed only by numeric choices."""
from pathlib import Path
import json
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"phase58"))
from catalog import plans
tables=plans(580)[-2:]
data=list(map(json.loads,(here/"recorded"/"decisions.jsonl").read_text().splitlines()))[9048:]
def ok(r,k):
    return all(table[r[k]]==table[r["target"]] for table in tables)


for name,f in (("eligible",lambda r:r["alt"]!=-1),("covered",lambda r:r["version"]>=0),
               ("edited",lambda r:r["version"]==1),("enabled",lambda r:r["enabled"])):
    rows=list(filter(f,data))
    print(name,len(rows),"pair contains target",sum(r["target"] in (r["base"],r["alt"]) for r in rows))
    print("correct joint",{k:sum(ok(r,k) for r in rows) for k in ("base","bare","examples","first","revision")})
    print("edits",sum(r["first"]!=r["revision"] for r in rows),"fixes",sum(ok(r,"revision") and not ok(r,"first") for r in rows),
          "loss",sum(ok(r,"first") and not ok(r,"revision") for r in rows))
    print("same",sum(r["first"]==r["bare"] for r in rows))
