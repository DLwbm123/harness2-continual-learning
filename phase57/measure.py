from normalize import HERE,ARMS,LETTERS,combine,view
from data57 import make57
from evaluate import expand,summarize,save_or_check
from collections import Counter

PAIRS=(("both","uniform"),("both","sign"),("both","pool"),("both","flipped"),("pool","uniform"))


def score(rows,cost):
    data=list(make57())
    for b,k in ((False,"pool"),(True,"both")):
        q,_,ms=zip(*(view(r.row,b) for r in data[:1536]))
        post=combine(q,ms)
        assert dict(Counter(str(sum(m)) for m in post))==cost[k]["candidates"]
    assert [p["n"] for p in cost["parts"]]==[1536]*2+[3072]*6
    table=expand(data[1536:],rows,ARMS)
    for r in table:
        r["stratum"]="all"
        r["site"]=r["style"]
    out=summarize(table,ARMS,PAIRS,570)
    for k in ("change","same"):
        # The older helper expects one row per site. Pool its record counts by wording.
        from analysislib import interval
        from collections import defaultdict
        for a,b in PAIRS:
            groups=defaultdict(lambda:[0,0])
            for x in table:
                for q in x["records"]:
                    if q["shift"]==(k=="change"):
                        group=groups[x["style"]]
                        group[0]+=int(q[a])-int(q[b])
                        group[1]+=1
            out[k]["diff"][a+"-"+b]=interval({"all":groups},570)
    polarity=[i for i,r in enumerate(data[1536::2]) if r.change=="polarity"]
    assert len(polarity)==384
    flip={a:sum(LETTERS.index(rows[i*2][a])^4==LETTERS.index(rows[i*2+1][a])
                for i in polarity) for a in ARMS}
    checks={k:out[k]["diff"]["both-uniform"][1]>=(0 if k=="all" else -.01)
            for k in ("all","binding","scope")}
    checks["all"]=out["all"]["diff"]["both-uniform"][1]>0
    for k in ("sign","pool"):
        checks[k]=out["all"]["diff"]["both-"+k][1]>0
    return dict(summary=out,flip=flip,passed=checks)


if __name__=="__main__":
    save_or_check(HERE,score)
