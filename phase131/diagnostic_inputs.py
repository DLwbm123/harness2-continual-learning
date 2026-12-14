"""Post hoc audit from sealed training-only logits. Read-only. Never used for fitting."""
from pathlib import Path
import json
import numpy as np

base=Path("trial131")
for n in (131,132,133):
    assert (Path(f"trial{n}")/"exit1").read_text().strip()=="0"
with np.load(base/"index.npz",allow_pickle=False) as f:
    all_rows=f["rows"]
use=all_rows[:,2]<24
rows=all_rows[use]
with np.load("trial133/events.npz",allow_pickle=False) as f:
    assert np.array_equal(rows[:,:6],f["rows"])
    events=f["events"]
pred=[]
for v in range(4):
    blocks=[]
    for path in sorted(base.glob(f"part{v}_*.npz")):
        with np.load(path,allow_pickle=False) as f:
            blocks.append(f["margin"].astype(float))
    x=np.concatenate(blocks)
    if v!=2:
        x=x[use]
    pred.append(1/(1+np.exp(-np.clip(x,-40,40))))
short,long,ask,review=pred
q=.5*(long+review)
group=np.asarray([int("".join("1" if bit else "0" for bit in bits),2)
                  for bits in zip(rows[:,3]>0,short>=.5,long>=.5,review>=.5)])
# Check the original recursion using explicit products over the later questions.
pairs={}
for i,(c,t,d,u,j,s,h) in enumerate(rows):
    pairs.setdefault((c,t,d,j),[]).append(i)
b=np.zeros(len(rows))
for ix in pairs.values():
    assert list(rows[ix,3])==list(range(len(ix))) and events[ix].sum()==1
    asked=[1.]+[np.clip(ask[rows[i,6]],.01,.99) for i in ix[1:]]
    for step,i in enumerate(ix):
        b[i]=asked[step]*np.prod([1.-v for v in asked[step+1:]])
    assert abs(b[ix].sum()-1.)<1.e-10
keep=rows[:,2]<16
askp=np.ones(len(rows))
mask=rows[:,6]>=0
askp[mask]=ask[rows[mask,6]]
print(json.dumps(dict(idx=rows[keep,:5].tolist(),g=group[keep].tolist(),b=b[keep].tolist(),
                      q=q[keep].tolist(),question=askp[keep].tolist())))
