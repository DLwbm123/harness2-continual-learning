from panel import test,HERE,ARMS,FORMS
from analyze import make,summarize
from analysislib import save_or_check

PAIRS=(("paired","ordinary"),("paired","shuffled"),("ordinary","frozen"),("shuffled","ordinary"))


def score(rows,cost):
    assert [r["n"] for r in cost["parts"]]==[3072]+[6144]*4
    g=make(rows,test(),ARMS,FORMS)
    out={k:summarize(r,ARMS,PAIRS,540) for k,r in g.items()}
    from analysislib import stats
    for k,items in g.items():
        same=[dict(site=r["site"],stratum=r["stratum"],**{a:r["v0"][a] and r["v1"][a]
                    for a in ARMS}) for r in items if not r["shift"] and r["new"]==2]
        out[k]["new2_same"]=stats(same,ARMS,PAIRS,540)
    main=out["plain"]["new2_change"]["diff"]
    keep=out["plain"]["new2_same"]["diff"]
    checks=dict(ordinary=main["paired-ordinary"][1]>0,shuffled=main["paired-shuffled"][1]>0,
                retention=keep["paired-ordinary"][1]>=-.01)
    return dict(forms=out,passed=checks)


if __name__=="__main__":
    save_or_check(HERE,score)
