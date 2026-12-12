"""Agreement with recorded native output. No accuracy data are needed for qualification."""
from design import HERE,stage,ARMS,CASES,CONDITIONS
from material import labels,make
from collections import Counter
import sys
import json
sys.path.insert(0,str(stage(53)))
from analysislib import save_or_check


def first(n):
    with (stage(n)/"recorded"/"decisions.jsonl").open() as f:
        return [json.loads(next(f)) for _ in range(9048)]


def score(rows,cost):
    assert len(rows)==18096
    assert len(cost["original"])==7 and sum(d["n"] for d in cost["original"])==9048
    assert len(cost["paired"])==2 and all(sum(d["n"] for d in s)==9048 for s in cost["paired"])
    old=first(65)
    replay=first(70)
    expected={f"canonical_{t}":9048*(t+1)//7-9048*t//7 for t in range(7)}
    y=labels()
    position=0
    match={}
    change={}
    check_old=Counter()
    for seed,revision in CASES:
        same={k:Counter() for k in CONDITIONS}
        shifts={k:Counter() for k in ("numeric_original","numeric_arrival","input_float","input_native")}
        for t,b in enumerate(make(y,seed,revision)):
            expected[f"frozen_{seed}_{t}"]=len(b["ids"])
            if t and seed!=650:
                expected.update({f"native_{t}_{a}":len(b["ids"]) for a in ARMS[1:]})
            for i in b["ids"]:
                s,time,key,*values=rows[position]
                assert (s,time,key)==(seed,t,i)
                if seed==650:
                    assert (s,t,i)==tuple(replay[position][:3])
                    assert old[position]["step"]==t
                    ref=[old[position][a] for a in ARMS]
                    for j,a in enumerate(ARMS):
                        check_old[a]+=int(values[0][j]==replay[position][j+4])
                else:
                    ref=values.pop()
                assert len(values)==len(CONDITIONS)
                for comp,result in zip(CONDITIONS,values,strict=True):
                    assert len(result)==len(ARMS)==len(ref)
                    assert all(type(v)==int and 0<=v<77 for v in result+ref)
                    for j,a in enumerate(ARMS):
                        same[comp][a]+=int(result[j]==ref[j])
                for k,(left,right) in zip(shifts,((0,1),(2,3),(0,2),(1,3)),strict=True):
                    for j,a in enumerate(ARMS):
                        shifts[k][a]+=int(values[left][j]!=values[right][j])
                position+=1
        match[str(seed)]=same
        change[str(seed)]=shifts
    observed={p["name"]:p["n"] for p in cost["parts"]}
    assert len(observed)==len(cost["parts"]) and observed==expected
    gate={c:min(g[c][a] for g in match.values() for a in ARMS)/9048>=.99 for c in CONDITIONS}
    selected=next((c for c in CONDITIONS if gate[c]),None)
    return dict(passed=gate,selected=selected,agreement=match,regenerated=check_old,differences=change)


if __name__=="__main__":
    save_or_check(HERE,score)
