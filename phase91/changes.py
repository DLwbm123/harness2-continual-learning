"""Post-evaluation linkage of actual decisions to the rooms available before each batch."""
from plan91 import HERE,ARMS,SEEDS
from material87 import targets,order
from rules90 import evidence
import json
from collections import Counter
from itertools import groupby


def main():
    y=targets()
    s=json.loads((HERE/"recorded"/"summary.json").read_text())
    outcomes=Counter()
    by_goal=Counter()
    per_user=Counter()
    examples={}
    rows=map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines())
    for (seed,section),check,notes in zip(groupby(rows,lambda v:v[0]),SEEDS,s["cost"]["traces"],strict=True):
        assert seed==check
        _,_,maps=order(y,seed,"pair")
        rooms={}
        for (t,batch),note in zip(groupby(section,lambda v:v[1]),notes,strict=True):
            def valid(c):
                return maps[t][c],maps[t+1][c]
            for r in batch:
                _,_,i,*_=r
                p=dict(zip(ARMS,r[3:-4],strict=True))
                a,b=p["safe"],p["renew"]
                if a==b:
                    continue
                flags=r[-3]
                assert flags>0
                chosen=[rooms[k] for k in rooms if flags&(1<<k)]
                extra=set().union(*(entry["extra"] for entry in chosen))
                assert extra
                good=valid(y[i])
                diff=int(valid(b)==good)-int(valid(a)==good)
                kind="fixed" if diff>0 else "lost" if diff<0 else "unchanged"
                outcomes[kind,b in extra]+=1
                if diff>0:
                    by_goal[y[i]]+=1
                    per_user[i]+=1
                if b in extra and kind not in examples and len(extra)==1:
                    examples[kind]=dict(seed=seed,step=t,index=i,answer=y[i],old=a,new=b,
                        old_routes=valid(a),new_routes=valid(b),truth=good,
                        details=[v for v in chosen if b in v["extra"]])
            for e in note["edits"]:
                k=e["room"]
                new=set(e["allow"]["renew"])-set(note["support"][k])
                counts=note["counts"][k]
                parts=[dict(q) for q in e["counts"]]
                details={}
                for c in sorted(new):
                    def entry(count,total):
                        return count,total,round(evidence(total,count,1),3)
                    details[c]=[entry(counts[c],sum(counts)),[entry(q.get(c,0),sum(q.values())) for q in parts]]
                rooms[k]=dict(room=k,step=t,extra=details,edits=e["changes"]["renew"])
    assert sum(outcomes.values())==s["events"]["repeat"]["changed"]
    assert sum(per_user.values())==s["events"]["repeat"]["rescued"]
    print("Predicted code was explicitly allowed by renewal",outcomes)
    print("Unique user requests rescued",len(per_user),"frequency",Counter(per_user.values()))
    print("Rescues by true intent",by_goal)
    print("Examples with one extra code",examples)


if __name__=="__main__":
    main()
