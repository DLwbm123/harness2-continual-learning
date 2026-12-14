"""Read-only CPU diagnosis of disputed archive positions after all learning.
These inputs contributed to the interventions. They are not a generalization test.
"""
from pathlib import Path
import json
from collections import defaultdict
import numpy as np

for i in (131,137,138,139):
    assert (Path(f"trial{i}")/"exit1").read_text().strip()=="0"
base=Path("trial131")
with np.load(base/"index.npz",allow_pickle=False) as z:
    rows=z["rows"]
blocks=[]
for part in sorted(base.glob("part0_*.npz")):
    with np.load(part,allow_pickle=False) as z:
        blocks.append(z["x"])
states=np.concatenate(blocks)
assert len(states)==len(rows)
with np.load("trial139/events.npz",allow_pickle=False) as z:
    ev=z["events"]
    assert np.array_equal(z["rows"],rows[rows[:,2]<24,:6])
train=rows[rows[:,2]<24]
states=states[rows[:,2]<24].astype(float)


def summarize(batch):
    grouped=defaultdict(list)
    for key,vec in batch:
        grouped[key].append(vec)
    mat=np.stack([v for key,v in batch])
    unique=np.stack([np.mean(v,axis=0) for v in grouped.values()])
    return dict(n=len(batch),distinct=len(grouped),correct=mat.sum(0).astype(int).tolist(),
                unique_rate=unique.mean(0).tolist(),
                fixed_vs_base=((mat[:,0,None]==0)&(mat[:,1:]==1)).sum(0).tolist(),
                lost_vs_base=((mat[:,0,None]==1)&(mat[:,1:]==0)).sum(0).tolist())


def diagnose():
    batches=defaultdict(list)
    for c in (0,1):
        with np.load(f"trial138/outN{c}.npz",allow_pickle=False) as a:
            log=a["log"]
            w=a["w"]
            order=a["order"]
        with np.load(f"trial139/outO{c}.npz",allow_pickle=False) as a:
            ok=a["log"][...,6]
            assert np.array_equal(a["log"][...,:6],log[...,:6])
            assert np.allclose(a["w"][:,:2],w[:,:2],rtol=0.,atol=1.e-9)
            w=np.concatenate([w,a["w"][:,2:3]],axis=1)
        for j,s,i in np.argwhere(log[...,2]==1):
            t=order[j,s]
            loc=np.flatnonzero((train[:,0]==c)&(train[:,1]==t)&(train[:,2]>=8)&(train[:,2]<16))
            idx=loc[log[j,s,i,0]]
            assert train[idx,2]==8+i
            related=loc[(train[loc,2]==train[idx,2])&(train[loc,4]==train[idx,4])]
            assert ev[related].sum()==1
            if train[idx,3]>train[related[ev[related]][0],3]:
                continue
            valid=(log[j,s,i,1]==ev[idx])
            accepted=bool(log[j,s,i,6])
            assert valid==ok[j,s,i]
            tag=("kept" if accepted else "missed") if valid else "incorrect"
            pred=w[j]@states[idx]>=.5
            vec=(pred==ev[idx]).astype(int)
            for code in (str(c),"both"):
                for category in (tag,"valid" if valid else "invalid","in_risk"):
                    batches[code+"_"+category].append((idx,vec))
    return {k:summarize(v) for k,v in batches.items()}


if __name__=="__main__":
    data=diagnose()
    assert data["both_in_risk"]["n"]==107
    print(json.dumps(data))
