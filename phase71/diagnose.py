"""Post hoc checks on teacher timing, false readiness, and short context overlap."""
from layout import HERE,ROOT,ARMS,DEPLOY,queries
from measure import inspect,compare
from collections import Counter
import json
import sys


def hindsight(rows):
    n=Counter()
    for r in rows:
        length=len(r["truth"])
        for j,start in enumerate(r["last"]):
            first=next((i for i,y in enumerate(r["truth"]) if y&(1<<j)),length)
            n["fields"]+=1
            n["unasked" if not start else "asked"]+=1
            n["singleton" if start==length-1 else "omitted" if start==length else "uncertain"]+=1
            n["after_last"]+=int(start==first<length)
            n["final"]+=int(first==length-1)
            n["valid"]+=int(start<=first<length)
            if start<length-1:
                n["after_last_uncertain"]+=int(start==first)
                n["final_uncertain"]+=int(first==length-1)
    return dict(n)


def problem(r,a):
    pending=excess=False
    state=0
    for row,y in zip(r["answers"][-1],r["truth"],strict=True):
        state|=row[DEPLOY.index(a)]
        if state!=y:
            pending=bool(y&~state)
            excess=bool(state&~y)
            return "both" if pending and excess else "missed" if pending else "early"
    return "correct"


def switch(rows,a,b):
    c=Counter()
    for r in rows:
        z,y=problem(r,a),problem(r,b)
        if z==y=="correct":
            c["both_correct"]+=1
        elif z=="correct":
            c["fixed_"+y]+=1
        elif y=="correct":
            c["lost_"+z]+=1
        else:
            c["both_wrong"]+=1
    return dict(c)


def overlap(dev):
    source=json.loads((ROOT/"runs"/HERE.name/"inputs.json").read_text())
    hist=set(v for b in source["batches"] for v in queries(b["cases"],source["specs"],False)[0])
    qis,spans=queries(source["dev"],source["specs"],False)
    allowed=[(j,i) for j,(left,right,w) in enumerate(spans)
              for i in range(left,right) if qis[i] in hist]
    drop=set(j for j,_ in allowed)
    clean=[r for j,r in enumerate(dev) if j not in drop]
    c=compare(inspect(clean))
    print("all exact matches",len(allowed),"distinct prompts",len({qis[i] for j,i in allowed}),
          "affected conversations",len(drop),"without",c["n"],c["correct"])
    print("without vs", {k:[round(100*y,2) for y in v] for k,v in c["diff"].items() if k in
                          ("interval-early","interval-long","interval-short","interval-uniform","interval-prior")})


def main():
    d=HERE/"recorded"
    data=json.loads((d/"summary.json").read_text())
    lines=list(map(json.loads,(d/"decisions.jsonl").read_text().splitlines()))
    n=data["cost"]["data"]["n_train"]
    hist,dev=lines[:n],lines[n:]
    print("train",hindsight(hist),"dev",hindsight(dev))
    for a in ("long","short","early","self","uniform","prior","uncensored"):
        print(a,switch(dev,"interval",a))
    print("stages",[e["all"] for e in data["dev"]])
    for a in ("long","short","early","self","interval"):
        bad=sum(int(any((v==(1<<r["n"])-1) and y!=v for y,v in zip(r["truth"],carry(r,a)))) for r in dev)
        print(a,"dialogues with any premature readiness",bad)
    if sys.argv[1:]==["with-input"]:
        overlap(dev)


def carry(r,a):
    h=0
    for row in r["answers"][-1]:
        h|=row[DEPLOY.index(a)]
        yield h


if __name__=="__main__":
    main()
