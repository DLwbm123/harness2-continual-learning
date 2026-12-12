from pathlib import Path
from stream import verify,FORMS
from analysislib import stats,save_or_check

ARMS=("frozen","single","varied")
PAIRS=(("single","frozen"),("varied","single"),("varied","frozen"))


def make(rows,records,arms,forms):
    it=iter(rows)
    out={form:[] for form in forms}
    for x in records:
        a,b=x.target(0),x.target(1)
        for form in forms:
            before,after=next(it),next(it)
            for i,rec in enumerate((before,after)):
                assert set(rec)==set(arms)|{"uid","form","version"}
                assert (rec["uid"],rec["form"],rec["version"])==(x.uid,form,i)
                assert all(type(rec[k]) is bool for k in arms)
            info=dict(uid=x.uid,site=x.site,stratum=(x.domain,x.new),domain=x.domain,new=x.new,
                      shift=a!=b,exception=x.exempt==x.tag,
                      v0={k:before[k]==a for k in arms},v1={k:after[k]==b for k in arms})
            out[form].append(info)
    assert next(it,None) is None
    return out


def summarize(records,arms,pairs,seed):
    def group(items,mode="joint"):
        flags=[]
        for r in items:
            f={a:r["v0"][a] and r["v1"][a] for a in arms} if mode=="joint" else r[mode]
            flags.append(dict(site=r["site"],stratum=r["stratum"],**f))
        return stats(flags,arms,pairs,seed)
    out=dict(all=group(records),before=group(records,"v0"),after=group(records,"v1"))
    for k in ("change","same","exception","irrelevant","new2","new2_change","new1_change"):
        keep=[r for r in records if dict(change=r["shift"],same=not r["shift"],
             exception=r["exception"],irrelevant=not r["shift"] and not r["exception"],
             new2=r["new"]==2,new2_change=r["new"]==2 and r["shift"],
             new1_change=r["new"]==1 and r["shift"])[k]]
        out[k]=group(keep)
    return out


def evaluate(rows,cost):
    assert [r["n"] for r in cost["parts"]]==[1536,1536,6144,6144,6144]
    table=make(rows,verify(530),ARMS,FORMS)
    out={f:summarize(g,ARMS,PAIRS,530) for f,g in table.items()}
    t=out["plain"]
    return dict(forms=out,passed=dict(interference=t["change"]["diff"]["single-frozen"][2]<0
                and t["before"]["diff"]["single-frozen"][1]>0))


if __name__=="__main__":
    save_or_check(Path(__file__).resolve().parent,evaluate)
