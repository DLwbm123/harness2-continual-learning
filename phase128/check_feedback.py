"""Post hoc audit from sealed training-only logits. Read-only. Never used for fitting."""
from pathlib import Path
import json
import os
import numpy as np

base=Path("trial128")
for n in (128,129,130):
    assert (Path(f"trial{n}")/"exit1").read_text().strip()=="0"
with np.load(base/"index.npz",allow_pickle=False) as f:
    all_rows=f["rows"]
use=all_rows[:,2]<16
rows=all_rows[use]
with np.load("trial130/events.npz",allow_pickle=False) as f:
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
risk=np.zeros(len(rows))
at_risk=np.zeros(len(rows))
for ix in pairs.values():
    assert list(rows[ix,3])==list(range(len(ix))) and events[ix].sum()==1
    asked=[1.]+[np.clip(ask[rows[i,6]],.01,.99) for i in ix[1:]]
    for step,i in enumerate(ix):
        b[i]=asked[step]*np.prod([1.-v for v in asked[step+1:]])
        risk[i]=1.-np.prod([1.-v for v in asked[step:]])
        at_risk[i]=int(not events[ix[:step]].any())
    assert abs(b[ix].sum()-1.)<1.e-10
report=[]
for c in range(2):
    archived=(rows[:,0]==c)&(rows[:,2]>=8)
    ref=(rows[:,0]==c)&(rows[:,2]<8)
    def detail(match):
        assert (rows[match,3]==0).all()
        return dict(n=int(match.sum()),first=int(events[match].sum()),weak=float(b[match].mean()),
                    weak_at_least_half=int((b[match]>=.5).sum()),teacher=float(q[match].mean()))
    first=archived&(group==0)
    stats=dict(all_first=detail(archived&(rows[:,3]==0)),unanimous_no=detail(first),
               fit_unanimous_no=detail(ref&(group==0)))
    for mode,n,y,w in (("N",129,b,risk),("S",130,events,at_risk)):
        with np.load(f"trial{n}/out{mode}{c}.npz",allow_pickle=False) as f:
            order=f["order"]
            actual=f["rules"][:,:,1]
        error=0.
        for j,seq in enumerate(order):
            for a in range(8):
                old=archived&np.isin(rows[:,1],seq[:a])
                num=np.bincount(group[old],weights=(y-w*q)[old],minlength=16)
                den=np.bincount(group[old],weights=w[old],minlength=16)
                error=max(error,float(abs(num/(4+den)-actual[j,a]).max()))
        assert error<1.e-10
        stats[mode]=dict(max_error=error,mean_last_shift=float(actual[:,-1,0].mean()),
                         min_last_shift=float(actual[:,-1,0].min()),max_last_shift=float(actual[:,-1,0].max()))
    report.append(stats)
print(json.dumps(report))

# Optionally emit numerical training inputs only for the offline action audit.
# This second line stays private. No response strings, Y/N annotations or evaluation data.
if os.environ.get("INCLUDE_TRAINING")=="1":
    print(json.dumps(dict(idx=rows[:,:5].tolist(),g=group.tolist(),b=b.tolist(),q=q.tolist())))
