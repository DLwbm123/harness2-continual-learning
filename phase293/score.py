"""Rebuild all reported metrics from the published per-ID outcomes, without a GPU."""
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "recorded"
STATES = ("raw", "seed", "vanilla", "protected")
PAIRS = [("raw","seed"),("seed","vanilla"),("seed","protected"),("vanilla","protected")]


def read(root, name):
    return json.loads((root / (name+".json")).read_text())


def category(r):
    if r["ok"]:
        return "pass"
    if r["db"] is None:
        return "premature"
    if not r["db"]:
        return "db_and_language" if r["nl"] == 0 else "db_only"
    assert r["nl"] == 0
    return "language_only"


def summarize(data):
    n = len(data)
    if not n:
        return {}
    passed = sum(x["ok"] for x in data)
    return dict(correct=passed, n=n, percent=100*passed/n,
                db_pass=sum(x["db"]==1 for x in data),
                categories=dict(Counter(map(category,data))),
                stops=dict(Counter(x["end"] for x in data)),
                tools=sum(x["tools"] for x in data), turns=sum(x["turns"] for x in data),
                malformed=sum(x["malformed"] for x in data),
                retries=sum(x["retry"] for x in data),
                errors=sum(x["errors"] for x in data),
                advisers=sum(x["calls"].get("adviser",0) for x in data))


def paired(before, after):
    assert [x["id"] for x in before] == [x["id"] for x in after]
    n = len(before)
    if n == 0:
        return {}
    d = [b["ok"]-a["ok"] for a,b in zip(before,after)]
    win, loss = d.count(1), d.count(-1)
    discord = win+loss
    p = min(1., 2*sum(math.comb(discord,k) for k in range(min(win,loss)+1))/2**discord)
    rng = np.random.default_rng(29317)
    res = rng.multinomial(n, np.array([win,loss,n-discord],dtype=float)/n, size=20000)
    lo, hi = np.percentile(100*(res[:,0]-res[:,1])/n,[2.5,97.5])
    both = sum(a["ok"] and b["ok"] for a,b in zip(before,after))
    return dict(n=n, wrong_to_right=win, right_to_wrong=loss, both_correct=both,
                both_wrong=n-win-loss-both, delta_pp=100*sum(d)/n, paired_ci95_pp=[float(lo),float(hi)],
                exact_mcnemar_p=p, lost_by_cause=dict(Counter(category(b) for a,b in zip(before,after)
                                                             if a["ok"] and not b["ok"])),
                gained_by_cause=dict(Counter(category(a) for a,b in zip(before,after)
                                             if b["ok"] and not a["ok"])))


def results(root=ROOT, require_all=True):
    alloc, labels = read(root,"allocation"), read(root,"labels")
    assert len(labels)==114 and set(labels.values()) <= {"simple","complex","drop"}
    out, bystate = {}, {}
    for key in ("simple","complex"):
        g = alloc[key]
        fit, val, test, ids = (g[k] for k in ("fit","val","test","eval"))
        pool = fit + val
        assert len(set(pool+test))==len(pool+test)
        assert set(test) <= set(ids)
        assert all(labels[x]==key for x in pool+ids) and len(ids)==len(set(ids))
        assert set(pool + ids) == {i for i,v in labels.items() if v==key}
        if key=="simple":
            assert ids == pool+test
        else:
            assert not set(pool).intersection(ids) and len(pool)==(len(pool)+len(ids))//5
        tables = {}
        for name in STATES:
            path = root/(name+"-"+key+".json")
            if not require_all and not path.is_file():
                continue
            block = read(root, name+"-"+key)
            state = block["state"]
            if name in bystate:
                assert bystate[name]==state
            bystate[name]=state
            data = block["rows"]
            assert [r["id"] for r in data] == ids
            assert all(x["ok"] in (0,1) and x["db"] in (0,1,None) and x["nl"] in (0,1,None) for x in data)
            assert all(x["ok"] == int(x["db"]==1 and x["nl"]!=0) for x in data)
            tables[name] = data
        subsets = {"primary": set(ids),"official_test": set(test)}
        if key=="simple":
            subsets.update(fit=set(fit),val=set(val),development=set(pool))
        else:
            subsets["unused_train"] = set(ids)-set(test)
        out[key] = {}
        for split, subset in subsets.items():
            d = {name:[x for x in rows if x["id"] in subset] for name,rows in tables.items()}
            changes = {a+"_to_"+b:paired(d[a],d[b]) for a,b in PAIRS if a in d and b in d}
            out[key][split] = dict(scores={name:summarize(rows) for name,rows in d.items()}, shifts=changes)
    if require_all:
        for name,label in [("seed","s"),("vanilla","v"),("protected","p")]:
            selected = read(root, label+"-selected")
            assert bystate[name]==selected["state"]
            h = selected["history"]
            if h:
                assert len(h)<=3 and max(h,key=lambda r:r["val_ok"])["state"]==bystate[name]
    out["selected"] = bystate
    return out


if __name__ == "__main__":
    r = results()
    (ROOT/"summary.json").write_text(json.dumps(r, indent=2, ensure_ascii=False)+"\n")
    for key in ("simple","complex"):
        for split in ("primary","official_test"):
            block = r[key][split]
            print(key,split,{k:str(v["correct"])+"/"+str(v["n"]) for k,v in block["scores"].items()})
            for pair, change in block["shifts"].items():
                print(pair, round(change["delta_pp"],2), "pp", [round(x,2) for x in change["paired_ci95_pp"]],
                      "gained",change["wrong_to_right"], "lost", change["right_to_wrong"])
