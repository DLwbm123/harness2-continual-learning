"""Evaluate behavior against the same readout and outcomes against withheld references."""
from plan82 import HERE,stage,POINTS,MODES,HEADS,PAIRS,RANK
import json
import sys
sys.path.insert(0,str(stage(58)))
from analysis58 import choices,stats,plans
from analysislib import save_or_check


def assess(rows,labels,head,j):
    block=[]
    same=[]
    for row,y in zip(rows,labels,strict=True):
        z={k:row[head][k][j] for k in MODES}
        assert all(type(i)==int and 0<=i<77 for i in z.values())
        block.append(dict(target=y,**z))
        same.append(dict(site=y,stratum=0,**{k:v==z["long"] for k,v in z.items()}))
    t=POINTS[j]
    both=choices(block,*plans(580)[t:t+2],MODES,PAIRS,820)
    both["match"]=stats(same,MODES,PAIRS,820)
    return both


def score(rows,cost):
    ref=list(map(json.loads,(stage(58)/"recorded"/"decisions.jsonl").read_text().splitlines()))[9048:]
    labels=[r["target"] for r in ref]
    assert len(labels)==len(rows)==924
    for b in rows:
        assert set(b)==set(HEADS)
        for head in HEADS:
            assert set(b[head])==set(MODES) and all(len(x)==len(POINTS) for x in b[head].values())
    assert [u["step"] for u in cost["updates"]]==list(POINTS)
    for d in cost["updates"]:
        assert d["stored"]==9048*(d["step"]+1)//7
        for branch,dim in (("whole",4096),("last",2048)):
            u=d[branch]
            assert u["params"]==(dim+18*2048)*(1+RANK)
            assert u["rank"]==RANK and 0<=u["share"]<=1.00001
    parts={r["name"]:r for r in cost["parts"]}
    assert len(cost["parts"])==len(parts)==14+len(HEADS)*len(POINTS)*len(MODES)
    for t in range(7):
        for name in ("teacher","student"):
            assert parts[f"{name}_{t}"]["n"]==9048*(t+1)//7-9048*t//7
    for t in POINTS:
        for h in HEADS:
            for m in MODES:
                assert parts[f"{t}_{h}_{m}"]["n"]==924
    assert max(cost["rounding"].values())<=924
    curves={h:[assess(rows,labels,h,j) for j in range(len(POINTS))] for h in HEADS}
    def pass_match(a):
        return all(curves[h][-1]["match"]["diff"]["predict-"+a][1]>0 for h in HEADS)
    match={a:pass_match(a) for a in MODES if a not in ("long","predict")}
    diff=curves["fixed"][-1]["joint"]["diff"]
    speed=parts["6_fixed_predict"]["seconds"]<parts["6_fixed_long"]["seconds"]
    primary=all(match[m] for m in ("short","state","attention","means"))
    practical=speed and all(diff["predict-"+m][1]>=-.01 for m in ("long","direct","early"))
    benefit=all(diff["predict-"+m][1]>0 for m in ("direct","early"))
    return dict(summary=curves["fixed"][-1],raw=curves["raw"][-1],earlier={k:v[:-1] for k,v in curves.items()},
                passed=dict(recovery=primary,practical=practical,speed=speed,benefit=benefit,match=match))


if __name__=="__main__":
    save_or_check(HERE,score)
