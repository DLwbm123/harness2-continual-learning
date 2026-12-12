"""Side-by-side primary endpoints from 64 and 69. Add the secondary memory contrasts."""
from pathlib import Path
import sys
import json
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"phase69"))
from multisource import revisions,DOMAIN
from analysis58 import plans,stats


def audit():
    a=json.loads((ROOT/"phase64"/"recorded"/"summary.json").read_text())
    b=json.loads((ROOT/"phase69"/"recorded"/"summary.json").read_text())
    step=[("bank",64,9048,"attempts",plans(580),a,"joint"),
          ("stable",69,14972,"domain",[DOMAIN]*8,b["worlds"]["domain"],"fine"),
          ("change",69,14972,"moving",revisions(),b["worlds"]["moving"],"joint")]
    result={}
    for label,num,n,field,table,s,key in step:
        raw=ROOT/f"phase{num}"/"recorded"/"decisions.jsonl"
        group=[]
        arms=("frozen","vote","long","short","restore","random")
        pairs=(("short","vote"),("restore","vote"),("short","long"),("restore","short"),("restore","random"))
        with raw.open() as fp:
            for _ in range(n):
                next(fp)
            for line in fp:
                row=json.loads(line)
                y=row["target"]
                for t,p in enumerate(row[field]):
                    def score(u):
                        if key=="fine":
                            return u==y
                        return all(m[y]==m[u] for m in table[t:t+2])
                    group.append(dict(site=y if num==64 else DOMAIN[y],step=t,stratum=0,
                                      **{a:score(p[a]) for a in arms}))
        seed=num*10
        test=stats(group,arms,pairs,seed)
        pre=s["summary"][key]
        # Paired draws need the same cluster insertion order to be identical.
        assert test["n"]==pre["n"] and all(test["correct"][k]==pre["correct"][k] for k in arms)
        for k,v in test["diff"].items():
            if k in pre["diff"]:
                assert v[0]==pre["diff"][k][0]
                test["diff"][k]=pre["diff"][k]
        used=s["usage"]
        t=used["long"]["seconds"]
        result[label]=dict(evidence=test,restore_long=pre["diff"]["restore-long"],seconds={a:used[a]["seconds"] for a in arms},
                     relative={a:used[a]["seconds"]/t for a in arms},
                     step=[{a:sum(r[a] for r in group if r["step"]==i) for a in arms} for i in range(7)])
    return result


if __name__=="__main__":
    for label,d in audit().items():
        print(label,{k: [round(100*x,2) for x in v] for k,v in d["evidence"]["diff"].items()})
        print("per step",[v["restore"]-v["short"] for v in d["step"]])
