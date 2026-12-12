"""Report mismatch types on the preregistered replay control, not new policy outcomes."""
from sequence import stage,ARMS
from itertools import islice
import json


def history(n):
    with (stage(n)/"recorded"/"decisions.jsonl").open() as fp:
        return [json.loads(q) for q in islice(fp,9048)]


direct=history(65)
simulated=history(70)
for j,a in enumerate(ARMS):
    different=[(r["target"],r[a],p[4+j],r["step"]) for r,p in zip(direct,simulated,strict=True)
              if r[a]!=p[4+j]]
    print(a,len(different),"only native",sum(y==u for y,u,v,t in different),
          "only replay",sum(y==v for y,u,v,t in different),
          "both wrong",sum(y!=u and y!=v for y,u,v,t in different))
for k,a in enumerate(("switch","adaptive","median")):
    print(a,"coverage differences",sum(bool(p[3]&(1<<k))!=r[a+"_use"]
          for r,p in zip(direct,simulated,strict=True)))
