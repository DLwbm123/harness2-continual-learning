"""Secondary diagnostics on the fixed published answers. Never selects a winning arm."""
from pathlib import Path
from collections import defaultdict,Counter
import json
import sys

ROOT=Path(__file__).resolve().parent.parent
COMPARISONS={
    48:(("registry","soft"),("registry","direct"),("registry","lexical")),
    50:(("active","answer"),("active","shared"),("active","pool"),("active","rolled")),
    51:(("installed","soft"),("installed","shared"),("active","installed"),("active","shared")),
    52:(("bound","flat"),("bound","entry"),("bound","isolated"),
        ("bound","soft"),("bound","shared"),("active","pool"))
}


def flags(n,r,k):
    if n in (51,52):
        return r["runs"][k]["number"]==sum(r["truth"])
    return r["delivered"][k]==sum(r["truth"])


def variation(rows,n,a,b,groupby):
    groups=defaultdict(list)
    for r in rows:
        groups[groupby(r)].append(int(flags(n,r,a))-int(flags(n,r,b)))
    delta=sum(map(sum,groups.values()))
    rate=delta/len(rows)
    omit=[(delta-sum(g))/(len(rows)-len(g)) for g in groups.values()]
    return dict(n=len(rows),net=delta,diff=rate,leave_out=[min(omit),max(omit)],
                groups=len(groups),wins=sum(sum(g)>0 for g in groups.values()),
                losses=sum(sum(g)<0 for g in groups.values()),
                ties=sum(sum(g)==0 for g in groups.values()))


def check(n):
    dest=ROOT/f"phase{n}"/"recorded"
    rows=list(map(json.loads,(dest/"decisions.jsonl").read_text().splitlines()))
    report=json.loads((dest/"summary.json").read_text())
    if n in (51,52):
        rows=[r for r in rows if r["stage"]==3]
        main=report["steps"]["3"]
    else:
        main=report["all"]
    if n==52:
        for r in rows:
            r["choice"]=r["choice"]["entry"]
    def form(r):
        return r["op"]+"_"+str(r["form"])
    result=dict(forms=dict(Counter(map(form,rows))),
                routing_errors=dict(Counter(form(r) for r in rows if r["choice"]!=r["op"])),
                comparisons={})
    if n==52:
        groups=defaultdict(list)
        for r in rows:
            groups[r['batch']].append(r)
        assert len(groups)==141 and all(len(g)==3 and len({r['op'] for r in g})==3
                                        for g in groups.values())
        result["complete_batches"]={k:sum(all(flags(n,r,k) for r in g) for g in groups.values())
                                    for k in rows[0]["runs"]}
    for a,b in COMPARISONS[n]:
        assert sum(flags(n,r,a) for r in rows)==main[a]["correct"]
        assert sum(flags(n,r,b) for r in rows)==main[b]["correct"]
        pair=result["comparisons"][a+"-"+b]={}
        for k,fn in (("forms",form),("months",lambda r:r["month"])):
            pair[k]=variation(rows,n,a,b,fn)
    return result


if __name__=="__main__":
    print(json.dumps({n:check(int(n)) for n in sys.argv[1:]},indent=2))
