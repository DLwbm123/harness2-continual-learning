from paths import HERE,ROOT,stage,ARMS,MODES,HEADS
import sys
import json
sys.path.insert(0,str(stage(58)))
from analysis58 import plans,stats,offline

PAIRS=(("state","direction"),("both","state"),("both","attention"),("both","other_state"),
       ("both","other_attn"),("both","mean"),("attention","short"),("both","long"))


def prepare(folder):
    p=ROOT/"runs"/folder.name
    rows=list(map(json.loads,(p/"decisions.jsonl").read_text().splitlines()))
    return rows,json.loads((p/"complete.json").read_text())


def score(rows,cost):
    ref=list(map(json.loads,(stage(58)/"recorded"/"decisions.jsonl").read_text().splitlines()))[9048:]
    assert len(rows)==len(ref)==924 and all(set(r)==set(ARMS) for r in rows)
    assert all(all(type(v)==int and 0<=v<77 for v in r.values()) for r in rows)
    assert len(cost["parts"])==len(ARMS) and {s["name"]:s["n"] for s in cost["parts"]}=={k:924 for k in ARMS}
    assert set(cost["details"])==set(ARMS)
    old,new=plans(580)[-2:]
    info={}
    for a in HEADS:
        groups={k:[] for k in ("match","fine","joint","changed","retained")}
        for r,b in zip(rows,ref,strict=True):
            y=b["target"]
            z={k:r[a+"_"+k] for k in MODES}
            def add(g,f):
                groups[g].append(dict(site=y,stratum=0,**{k:f(i) for k,i in z.items()}))
            def joint(i):
                return (old[i],new[i])==(old[y],new[y])
            add("match",lambda i:i==z["long"])
            add("joint",joint)
            add("fine",lambda i:i==y)
            add("changed" if old[y]!=new[y] else "retained",joint)
        info[a]={g:stats(v,MODES,PAIRS,730) for g,v in groups.items()}
    agreement={a:{k:info[a]["match"]["correct"][k]/924 for k in ("identity","both")} for a in HEADS}
    d=info["fixed"]["match"]["diff"]
    gates=dict(fidelity=all(min(t.values())>=.97 for t in agreement.values()),
               **{k:v[1]>0 for k,v in d.items() if k!="both-long"})
    return dict(summary=info["fixed"],raw=info["raw"],agreement=agreement,passed=gates)


if __name__=="__main__":
    offline(HERE,score,prepare)
