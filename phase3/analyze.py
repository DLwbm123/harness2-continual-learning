"""Compute clustered paired estimates from completed streams, including negative results."""
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root=Path(sys.argv[1]); orders=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
data=defaultdict(dict)
for p in sorted(root.glob("*/*/matrix.json")):
    domain,seq=p.parent.parent.name,int(p.parent.name)
    rows=json.loads(p.read_text()); order=orders[seq%4]
    for arm in {r["arm"] for r in rows}:
        acc={(r["stage"],r["task"]):r["correct"]/r["n"] for r in rows if r["arm"]==arm}
        avg=statistics.mean
        data[domain,seq][arm]={"final":avg(acc[4,j] for j in order),
            "learn":avg(acc[t,j]-acc[t-1,j] for t,j in enumerate(order,1)),
            "bwt":avg(acc[4,j]-acc[t,j] for t,j in enumerate(order[:3],1)),
            "forget":avg(max(acc[k,j] for k in range(t,5))-acc[4,j] for t,j in enumerate(order[:3],1))}
report={"streams":len(data),"arms":{},"paired_final":{},"agent":{}}
if data:
    for arm in next(iter(data.values())):
        report["arms"][arm]={k:statistics.mean(d[arm][k] for d in data.values()) for k in ("final","learn","bwt","forget")}
    for other in ("global","raw","reject","latest","frozen"):
        groups=defaultdict(list)
        for (domain,_),d in data.items():groups[domain].append(d["scoped"]["final"]-d[other]["final"])
        rng=random.Random(917)
        samples=sorted(statistics.mean(x for g in groups.values() for x in rng.choices(g,k=len(g))) for _ in range(4000))
        report["paired_final"][other]=[statistics.mean(x for g in groups.values() for x in g),samples[99],samples[3899]]
for p in root.glob("*/*/agent/*/outcome.json"):
    x=json.loads(p.read_text()); a=report["agent"].setdefault(x["arm"],dict(n=0,correct=0,missing=0,called=0))
    a["n"]+=1; a["correct"]+=x["correct"];a["missing"]+=x["answer"] is None;a["called"]+=x["helper_called"]
print(json.dumps(report,indent=2))
