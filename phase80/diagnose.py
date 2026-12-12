"""How much did actual extra calls change the answer at the time? Does not remove their later training value."""
from setup80 import HERE,WORLDS,ARMS,SEEDS,corpus,stream
from create80 import labels,tables
from collections import Counter
import json


def changes():
    it=map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines())
    result={w:[Counter() for _ in range(7)] for w in WORLDS}
    for s in SEEDS:
        w=corpus(s)
        gold=labels(w)
        route=tables(s)
        for t,b in enumerate(stream(s)):
            old,new=route[t:t+2]
            a=result[w][t]
            for j in b:
                k,r,i,flag,*extra=next(it)
                assert (k,r,i)==(s,t,j)
                y=gold[j]
                z=dict(zip(ARMS,extra[:len(ARMS)],strict=True))
                def ok(v):
                    return int((old[v],new[v])==(old[y],new[y]))
                long=ok(z["all"])
                served=ok(z["single"])
                exact=ok(z["joint"])
                a.update(n=1,all=long,delivered=served,joint=exact,keep=ok(z["keep"]),scalar=ok(z["scalar"]))
                if not t:
                    continue
                short=ok(extra[-1])
                if flag&16:
                    a.update(calls=1,corrected=int(served>short),harmed=int(served<short),
                             queried=served-long)
                else:
                    assert extra[-1]==z["single"]
                    a.update(unqueried=served-long)
                if bool(flag&8)!=bool(flag&16):
                    a.update(different=1,different_net=served-exact)
    assert next(it,None) is None
    return result


if __name__=="__main__":
    for w,rows in changes().items():
        grand=Counter()
        print(w)
        for t,z in enumerate(rows):
            print(t+1,*[z[k] for k in ("n","all","delivered","keep","scalar","calls","corrected","harmed","queried","unqueried")])
            grand.update(z)
        print(dict(grand))
