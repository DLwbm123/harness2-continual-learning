"""Audit blind and supervised learning separately, without using evaluation labels."""
import sys
from pathlib import Path
import time
import json
from itertools import combinations
import numpy as np
from config import BLIND,SUP,NAMES,POOLS


HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"runs"/"phase146"
PREV=OUT.parent/"phase140"
PUB=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase140"))
from audit import get,orders


def job(n):
    d=OUT/str(n)
    assert (d/"exit1").read_text().strip()=="0"
    meta=json.loads((d/"complete.json").read_text())
    if n>146:
        assert tuple(meta["arms"])==(SUP if n==148 else BLIND)
        assert meta["has_probe"]==(n==148)
        assert meta["clean"]["mismatches"]==0 and max(meta["checks"])<1.e-8
        assert meta["sealed"]<time.time()
    return meta


def verify_positions(z,ref,c):
    with np.load(OUT/"146"/"bank.npz",allow_pickle=False) as b:
        table=b["rows"]
        labels=b["targets"]
    assert not labels[table[:,6]].any() and labels[table[:,7]].all()
    bank={}
    for row in table:
        assert np.array_equal(bank.setdefault(tuple(row[:3]),row[8:]),row[8:])
    mask=np.zeros((64,4,8),bool)
    evidence=np.zeros_like(mask)
    info=np.zeros((64,4,8,4),int)
    for j,s,i in zip(*np.where(ref["log"][...,6]==1)):
        k,y=ref["log"][j,s,i,:2]
        row=bank.get((c,ref["order"][j,s],k))
        if row is None:
            continue
        assert y==row[-1]
        mask[j,s,i]=True
        evidence[j,s,i]=row[0]
        info[j,s,i]=row
    assert np.array_equal(mask,z["eligible"])
    assert np.array_equal(z["order"],ref["order"]) and np.array_equal(z["bound"],ref["bound"])
    assert np.array_equal(z["counts"],z["chosen"].sum(-1))
    use=z["chosen"][:,:,2 if "table" in z else 6]
    assert np.array_equal(z["generation"][...,0],use.sum(-1))
    assert np.array_equal(z["generation"][...,1:5],(info*use[...,None]).sum(2))
    return mask,evidence


def blind():
    job(146)
    job(147)
    out=[]
    for c in (0,1):
        z=get(OUT/"147"/f"out{c}.npz")
        ref=get(PREV/"141"/f"out{c}.npz",("order","log","priority","mask","bound"))
        last=get(OUT.parent/"phase143"/"144"/f"out{c}.npz")
        assert np.array_equal(z["order"],list(orders()))
        valid,direct=verify_positions(z,ref,c)
        mask=ref["mask"]&(ref["log"][...,6]==1)
        use=valid&mask
        assert not z["chosen"][:,:,0].any()
        assert (z["chosen"][:,:,1:3]==mask[:,:,None,:]).all()
        assert (z["chosen"][:,:,3:7]==use[:,:,None,:]).all()
        assert np.array_equal(z["chosen"][:,:,7],use&direct)
        for k in ("prior","fresh","new","same","post","final"):
            assert np.array_equal(z[k][:,:3],last[k][:,[0,1,4]])
        assert np.allclose(z["w"][:,:3],last["w"][:,[0,1,4]],rtol=0,atol=1.e-8)
        out.append((z,ref))
    assert np.array_equal(sum(z["counts"].sum((0,1)) for z,_ in out),[0,416,416,93,93,93,93,14])
    return out


def prepare():
    z=blind()
    assert not (OUT/"148"/"out0.npz").exists()
    # Use the exact same 128 training probes as the previous round.
    subset=get(PREV/"probe.npz")
    rows,y=subset["rows"],subset["events"]
    assert set(rows[:,2])==set(range(16,24)) and len(np.unique(rows[:,:3],axis=0))==128
    assert y.dtype==bool and set(subset)=={"rows","events"}
    np.savez_compressed(OUT/"probe.npz",**subset)
    print("blind arms",BLIND,"accepted",sum(x["counts"][...,6].sum() for x,_ in z))
    print("generation",[x["generation"].sum((0,1)).tolist() for x,_ in z])

def gt_check(ref,g):
    assert np.array_equal(g["order"],ref["order"])
    assert np.array_equal(g["bound"],ref["bound"])
    assert np.array_equal(g["counts"],g["chosen"].sum(-1))
    assert (g["chosen"]==g["chosen"][:,:,:1]).all()
    active=g["eligible"]
    assert not (g["chosen"]&~active[:,:,None,:]).any()
    probe=np.zeros((64,4,2,3),int)
    trials=np.zeros((64,4),int)
    positive=np.zeros_like(trials)
    for j,s in np.ndindex(64,4):
        ids=[int(i) for i in ref["priority"][j,s,-1] if active[j,s,i]]
        subsets=[()]+[(i,) for i in ids]+list(combinations(ids,2))
        masks=[sum(1<<i for i in u) for u in subsets]
        a=g["table"][j,s]
        assert set(np.flatnonzero(a[:,0]>=0))==set(masks)
        assert a.max()<=8 and a[masks].min()>=0
        delta=a[masks]-a[0]
        trials[j,s]=len(masks)-1
        alive=np.flatnonzero(delta.sum(-1)>0)
        positive[j,s]=len(alive)
        if len(alive):
            for score in (delta.sum(-1),(delta>0).sum(-1),-(delta<0).sum(-1),-np.array(list(map(len,subsets)))):
                alive=alive[score[alive]==score[alive].max()]
            pick=alive[0]
        else:
            pick=0
        probe[j,s]=a[[0,masks[pick]]]
        assert set(subsets[pick])==set(np.flatnonzero(g["chosen"][j,s,2]))
    return dict(probe=probe,trials=trials,positive=positive,eligible=active.sum(-1))


def sealed():
    blind_data=blind()
    left,right=job(147),job(148)
    assert left["sealed"]<float((OUT/"148"/"run1.log").read_text().split()[1])<right["sealed"]
    all_rows=[]
    for c,(b,ref) in enumerate(blind_data):
        g=get(OUT/"148"/f"out{c}.npz")
        allowed,_=verify_positions(g,ref,c)
        assert np.array_equal(b["eligible"],allowed)
        pos=get(OUT/"147"/f"pos{c}.npz")
        other=get(OUT/"148"/f"pos{c}.npz")
        assert all(np.array_equal(v,other[k]) for k,v in pos.items())
        row=gt_check(ref,g)
        row.update(order=b["order"],bound=b["bound"],counts=np.concatenate([b["counts"],g["counts"]],2),
                   generation=np.stack([b["generation"],g["generation"]],2))
        for k in ("second","new","fresh","prior","same","post","final","near"):
            n=len(pos["old" if k in ("post","final","near") else k])
            a=np.stack([b[k],g[k]],2) if k=="near" else np.concatenate([b[k],g[k]],1)
            row[k]=np.unpackbits(a,axis=-1,count=n,bitorder="little").astype(bool)
        for j in range(64):
            assert (row["post"][j,:,:row["bound"][j,4]]==row["post"][j,:1,:row["bound"][j,4]]).all()
            for s in range(4):
                lo,hi=row["bound"][j,[s+1,s+4]]
                u=row["near"][j,s]
                assert not u[...,:lo].any() and not u[...,hi:].any()
                for i,a in enumerate((6,10)):
                    if not row["counts"][j,s,a]:
                        assert np.array_equal(u[i,0],u[i,1])
        usage={}
        for name,v,i in (("link",b,6),("observed",b,7),("gt_link",g,2)):
            src={(int(v["order"][j,s]),int(ref["log"][j,s,h,0])) for j,s,h in zip(*np.where(v["chosen"][:,:,i]))}
            usage[name]=dict(unique_sources=len(src),streams=int((v["counts"][:,:,i].sum(1)>0).sum()))
        all_rows.append((row,pos,usage))
    return all_rows


if __name__=="__main__":
    prepare()
