"""After scoring only. Reconstruct the frozen prefix decisions on CPU, using training data only."""
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import json

for num in (131,132,133,134,135,136):
    assert (Path(f"trial{num}")/"exit1").read_text().strip()=="0"
folder=Path("trial131")
with np.load(folder/"index.npz",allow_pickle=False) as z:
    use=z["rows"][:,2]<16
    rows=z["rows"][use]
with np.load("trial136/events.npz",allow_pickle=False) as z:
    train=z["rows"][:,2]<16
    assert np.array_equal(rows[:,:6],z["rows"][train])
    labels=z["events"][train]

def read(k,name="margin"):
    blocks=[]
    for path in sorted(folder.glob(f"part{k}_*.npz")):
        with np.load(path,allow_pickle=False) as z:
            blocks.append(z[name])
    data=np.concatenate(blocks)
    return (data if k==2 else data[use]).astype(float)


x=read(0,"x")
long,ask,review=[1./(1.+np.exp(-np.clip(read(k),-40,40))) for k in (1,2,3)]
q=((long+review)/2.).clip(.01,.99)
question=np.ones(len(x))
flag=rows[:,6]>=0
question[flag]=ask[rows[flag,6]].clip(.01,.99)
links=defaultdict(list)
for i,(c,t,d,u,j,*_) in enumerate(rows):
    links[c,t,d,j].append(i)
known=np.zeros(len(x),dtype=bool)
target=known.copy()
true_risk=known.copy()
weight=np.zeros((2,len(x)))
reg_y=np.zeros_like(weight)
for ix in links.values():
    assert np.array_equal(rows[ix,3],np.arange(len(ix))) and labels[ix].sum()==1
    a=question[ix]
    k=np.flatnonzero(a>=.8)[-1]
    known[ix[:k]]=True
    if k==len(ix)-1:
        target[ix[k]]=known[ix[k]]=True
    true_risk[ix[:int(labels[ix].argmax())+1]]=True
    if rows[ix[0],2]<8:
        f=q[ix]*np.r_[1.,np.cumprod(1.-q[ix])[:-1]]
        b=a*np.r_[np.cumprod(1.-a[::-1])[-2::-1],1.]
        v=np.sqrt(f*b)
        v/=v.sum()
        for r,mass in enumerate((v,.5*(v+labels[ix]))):
            w=np.sqrt(np.cumsum(mass[::-1])[::-1])
            weight[r,ix]=w
            reg_y[r,ix]=np.divide(mass,w,out=np.zeros_like(mass),where=w>0)


def audit(c,m):
    mode=int(m=="G")
    avail=known if m=="N" else true_risk
    y=target if m=="N" else labels
    archive=np.flatnonzero((rows[:,0]==c)&(rows[:,2]>=8)&avail)
    positions=[[archive[(rows[archive,1]==t)&(rows[archive,2]==i+8)] for i in range(8)] for t in range(8)]
    fit=(rows[:,0]==c)&(rows[:,2]<8)
    store=Path("trial135" if m=="N" else "trial136")
    with np.load(store/f"out{m}{c}.npz",allow_pickle=False) as z:
        order,masks,stats,stored=z["order"],z["masks"],z["stats"],z["w"][:,0]
    counts=[Counter() for _ in range(3)]
    distinct=[set() for _ in counts]
    wrong=[set() for _ in counts]
    disputed=[set() for _ in counts]
    cache={}
    for j,seq in enumerate(order):
        for s,t in enumerate(seq[:4]):
            prefix=tuple(sorted(seq[:s+5]))
            if prefix not in cache:
                which=fit&np.isin(rows[:,1],prefix)
                a=x[which]*weight[mode,which,None]
                mat=a@a.T
                mat.flat[::len(a)+1]+=.01
                cache[prefix]=a.T@np.linalg.solve(mat,reg_y[mode,which])
            w=cache[prefix]
            if s==3:
                assert np.max(np.abs(w-stored[j]))<1.e-8
            chosen=np.full(8,-1)
            for i,ix in enumerate(positions[t]):
                if not len(ix):
                    continue
                gap=(2.*y[ix]-1.)*(x[ix]@w-.5)
                v=gap.argmin()
                if gap[v]<.5:
                    chosen[i]=ix[v]
            for a in range(3):
                idx=chosen[masks[j,a,s]&(chosen>=0)]
                pred=(x[idx]@w>=.5)
                conflict=pred!=y[idx]
                good=(labels[idx]==y[idx])&true_risk[idx]
                assert list(stats[j,s,a])==[int(masks[j,a,s].sum()),len(idx),int(conflict.sum())]
                counts[a].update(used=len(idx),valid=int(good.sum()),positive=int(y[idx].sum()),
                                 conflict=int(conflict.sum()),valid_conflict=int((good&conflict).sum()),
                                 after_first=int((~true_risk[idx]).sum()),
                                 wrong_at_risk=int((~good&true_risk[idx]).sum()),
                                 conflict_after_first=int((conflict&~true_risk[idx]).sum()),
                                 conflict_wrong_at_risk=int((conflict&~good&true_risk[idx]).sum()))
                distinct[a].update(idx)
                wrong[a].update(idx[~good])
                disputed[a].update(idx[conflict])
    for a in range(3):
        counts[a].update(distinct=len(distinct[a]),distinct_invalid=len(wrong[a]),
                         distinct_conflict=len(disputed[a]),
                         distinct_valid_conflict=len(disputed[a]-wrong[a]))
    return counts


if __name__=="__main__":
    print(json.dumps({m+str(c):audit(c,m) for c in range(2) for m in "NSG"}))
