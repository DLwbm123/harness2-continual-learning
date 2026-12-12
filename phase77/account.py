"""Per-condition and shared-cache costs. Includes the original, already-paid history passes."""
from plan77 import stage,HERE
import json


def get(i):
    return json.loads((stage(i)/"recorded"/"summary.json").read_text())


def history(stages):
    parts=[]
    for i in stages:
        p=[r for r in get(i)["cost"]["parts"] if r["name"].startswith("history" if i!=69 else "h")]
        assert len(p)==(7 if i!=69 else 14)
        parts.extend(p)
    return {k:sum(v[k] for v in parts) for k in ("tokens","seconds")}


def summary():
    s=get(77)
    bank=history([60,64])
    other=history([69])
    total={}
    for w,v in s["worlds"].items():
        h=bank if w=="bank" else other
        learned=sum(q["seconds"] for q in s["cost"]["batches"][w])
        total[w]=dict(history=h,crossfit_and_fit=learned)
    for k,repeat in (("serve",0),("shared_history",1),("each_history",2)):
        when={q:(bank[q]+repeat*other[q] if repeat else 0.) for q in ("tokens","seconds")}
        total[k]={}
        for arm in ("paired","fixed","short","long"):
            line={q:when[q]+sum(d["usage"][arm][q] for d in s["worlds"].values()) for q in when}
            if repeat and arm=="paired":
                line["seconds"]+=s["cost"]["learning"]
            total[k][arm]=line
        total[k]["saved"]=1-total[k]["paired"]["tokens"]/total[k]["fixed"]["tokens"]
    return total


if __name__=="__main__":
    print(json.dumps(summary(),indent=2))
