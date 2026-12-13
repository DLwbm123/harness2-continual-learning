"""Descriptive decompositions on historical requests only, after the frozen evaluation."""
from rules90 import HERE,SCENES,SEEDS,ARMS
from material87 import order,targets,DOMAIN
from collections import Counter,defaultdict
import json


def audit():
    y=targets()
    counts=defaultdict(Counter)
    by_domain=defaultdict(lambda:defaultdict(Counter))
    data=HERE/"recorded"
    reader=iter(map(json.loads,(data/"decisions.jsonl").read_text().splitlines()))
    score=json.loads((data/"summary.json").read_text())
    traces=iter(score["cost"]["traces"])
    for k,scene in enumerate(SCENES):
        for seed in SEEDS:
            plan,names,versions=order(y,seed,scene)
            trace=next(traces)
            for t,b in enumerate(plan["batches"]):
                support=set() if not t else set().union(*trace[t-1]["support"])
                for i in b["ids"]:
                    row=next(reader)
                    assert row[:4]==[k,seed,t,i]
                    if scene=="pair" and t>=10:
                        key="second" if t<20 else "third"
                    elif scene=="overlap" and 0<t<10:
                        key="new" if DOMAIN[y[i]]==names[t] else "old"
                    else:
                        continue
                    a,eager,c,_,_=row[-5:]
                    p=dict(zip(ARMS,row[4:-5],strict=True))
                    g=y[i]
                    s=DOMAIN[g]
                    correct={arm:int(all(v[w]==v[g] for v in versions[t:t+2])) for arm,w in p.items()}
                    fixed=p["initial"]
                    record=Counter(n=1,**correct,known=int(g in support),
                                   eligible=int(p["frozen"] in support),
                                   prior=int(a>=0),eager=int(eager>=0),admitted=int(c>=0),
                                   added=int(c>=0>a),raw_exact=int(p["frozen"]==g))
                    for arm in ("original","slow","both"):
                        bad=fixed==g and p[arm]!=g
                        record[arm+"_spoiled"]=int(bad)
                        record[arm+"_foreign"]=int(bad and DOMAIN[p[arm]]!=s)
                        record[arm+"_fixed"]=int(fixed!=g and p[arm]==g)
                    for arm in ("original","nearest","instant","initial"):
                        record[arm+"_wins"]=int(correct["both"]>correct[arm])
                        record[arm+"_losses"]=int(correct["both"]<correct[arm])
                    counts[key].update(record)
                    by_domain[key][s].update(record)
                    if key in ("new","old") and c>=0>a:
                        counts[key+"_added"].update(record)
                    if key in ("new","old") and eager>=0>c:
                        counts[key+"_rejected"].update(record)
    assert next(reader,None) is None and next(traces,None) is None
    for group,scene,name in [("old","overlap","early"),("new","overlap","new_context"),
                              ("second","pair","second"),("third","pair","third")]:
        check=score["worlds"][scene]["summary"][name]
        assert counts[group]["n"]==check["n"]
        assert all(counts[group][a]==check["correct"][a] for a in ARMS)
    return counts,by_domain


if __name__=="__main__":
    rows,domains=audit()
    for names in [("n","known","eligible","prior","eager","admitted","added","raw_exact"),
                  ("n","frozen","initial","original","nearest","both","original_wins","original_losses"),
                  ("n",*(a+"_"+k for a in ("original","slow","both") for k in ("spoiled","foreign","fixed")))]:
        print("set",*names)
        for group,v in sorted(rows.items()):
            print(group,*(v[k] for k in names))
    print("net correct counts over the previous rule and over retrieval, by source domain")
    for group,source in sorted(domains.items()):
        for base in ("original","nearest"):
            net=[q["both"]-q[base] for _,q in sorted(source.items())]
            print(group,base,net)
