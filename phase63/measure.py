"""Cluster all visits of an intent, including each repeated development utterance."""
from pathlib import Path
import sys
from collections import Counter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from analysis58 import offline,check,stats,arrival,plans

ARMS=("frozen","vote","full","accepted","inner","preserve")
PAIRS=tuple(("preserve",a) for a in ARMS[:-1])+(("inner","full"),("full","vote"))


def score(rows,cost):
    train,end=rows[:9048],rows[9048:]
    final=[{k:r[k] for k in ("index","target","step")}|r["attempts"][-1] for r in end]
    # In stage 58 "accepted" was a post-receipt label. Here it is a
    # pre-receipt prediction, which can legitimately miss its queue.
    def validation_name(key):
        return "before_receipt" if key=="accepted" else key
    validation=[{validation_name(k):v for k,v in r.items()} for r in train+final]
    tables=check(validation,cost,tuple(map(validation_name,ARMS)))
    assert len(end)==924 and set(Counter(r["target"] for r in end).values())=={12}
    assert len(cost["parts"])==7*len(ARMS) and all(p["n"]==924 for p in cost["parts"])
    assert all(set(r)=={"index","step","target",*ARMS} for r in train)
    assert all(set(r)=={"index","step","target","attempts"} and len(r["attempts"])==7 for r in end)
    assert all(set(p)==set(ARMS) and all(type(i)==int and 0<=i<77 for i in p.values()) for r in end for p in r["attempts"])
    history=arrival(train,tables,ARMS)
    assert len(cost["updates"])==7
    blocks=[]
    for t,u in enumerate(cost["updates"]):
        prefixes=list(zip(*tables[:t+1]))
        assert u["columns"]==len(set(prefixes)) and u["coefficients"]==2048*u["columns"]
        assert u["error"]<1.e-5
        old,new=tables[t:t+2]
        split=[len({new[j] for j,key in enumerate(prefixes) if key==pref})>1 for pref in prefixes]
        block=[]
        for r in end:
            y=r["target"]
            a=r["attempts"][t]
            block.append(dict(site=y,stratum=0,stage=t,changed=old[y]!=new[y],split=split[y],
                   fine={k:y==a[k] for k in ARMS},old={k:old[y]==old[a[k]] for k in ARMS},
                   new={k:new[y]==new[a[k]] for k in ARMS},
                   joint={k:(old[y],new[y])==(old[a[k]],new[a[k]]) for k in ARMS}))
        blocks.append(block)
    main=sum(blocks[:-1],[])
    def evaluate(group,key="joint"):
        return stats([dict(site=r["site"],stratum=0,**r[key]) for r in group],ARMS,PAIRS,630)
    def counts(group,key):
        return {a:sum(r[key][a] for r in group) for a in ARMS}
    out={k:evaluate(main,k) for k in ("fine","joint","old","new")}
    for kind,names in (("changed",("retained","changed")),("split",("merged","split"))):
        for value,name in enumerate(names):
            out[name]=evaluate([r for r in main if r[kind]==value])
    out["later"]=evaluate(sum(blocks[1:6],[]))
    out["final"]=evaluate(blocks[-1])
    by_time=[dict(joint=counts(b,"joint"),fine=counts(b,"fine"),split=sum(r["split"] for r in b),
                   split_joint=counts([r for r in b if r["split"]],"joint")) for b in blocks]
    final_diff={a:sum(r[a]!=r["preserve"] for r in final) for a in ("full","inner")}
    d=out["joint"]["diff"]
    gates=dict(primary=all(d["preserve-"+k][1]>0 for k in ("full","accepted")) and d["preserve-vote"][1]>=-.01,
               within=out["split"]["diff"]["preserve-inner"][1]>0)
    return dict(history=history,summary=out,passed=gates,by_time=by_time,disagreements=final_diff)


if __name__=="__main__":
    offline(HERE,score)
