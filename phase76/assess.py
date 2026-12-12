from spec76 import HERE,stage,ARMS,SEEDS,WORLDS,prerequisite
from measure import replay,save_or_check,make,labels
from collections import Counter


def score(rows,cost):
    prerequisite()
    n=len(WORLDS)*len(SEEDS)
    assert len(rows)==9048*n and len(cost["updates"])==len(cost["different"])==n
    expected={}
    truth=labels()
    for k in range(len(WORLDS)):
        for seed in SEEDS:
            for t,p in enumerate(make(truth,seed,WORLDS[k])[0]):
                expected[f"input_{k}_{seed}_{t}"]=len(p["ids"])
                if seed==SEEDS[0] and t:
                    expected[f"confirm_{k}_{t}"]=len(p["ids"])
    assert len(expected)==len(cost["parts"]) and {p["name"]:p["n"] for p in cost["parts"]}==expected
    agreement={w:Counter() for w in WORLDS}
    def values():
        for row in rows:
            k,seed,t,i,*result,ref=row
            assert len(result)==len(ARMS)+4
            if seed==SEEDS[0]:
                assert type(ref)==int and 0<=ref<77
                c=agreement[WORLDS[k]]
                correct=int(result[len(ARMS)-1]==ref)
                c["n"]+=1
                c["equal"]+=correct
                if result[-4]>=0:
                    c["active"]+=1
                    c["equal_active"]+=correct
            else:
                assert ref==-1
            yield row[:-1]
    it=values()
    worlds={w:replay(it,cost,truth,k) for k,w in enumerate(WORLDS)}
    assert next(it,None) is None and all(r["n"]==9048 for r in agreement.values())
    gate=all(r["equal"]>=.99*r["n"] for r in agreement.values())
    different={a:sum(v) for a,v in zip(ARMS,zip(*cost["different"]),strict=True)}
    assert different["frozen"]==0
    return dict(agreement=agreement,different=different,worlds=worlds,
                passed=dict(fidelity=gate,**{w:x["passed"] for w,x in worlds.items()}))


if __name__=="__main__":
    save_or_check(HERE,score)
