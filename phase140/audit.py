"""Validate the blind branch before preparing the training-only GT file."""
import time
import json
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
from settings import DRAWS,priority

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"runs"/"phase140"
PUBLIC=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase125"))
from schedule import orders


def get(path,keys=None):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in (keys or f.files)}


def finished(n):
    job=OUT/str(n)
    assert (job/"exit1").read_text().strip()=="0"
    meta=json.loads((job/"complete.json").read_text())
    if n>140:
        assert meta["has_probe"]==(n==142) and meta["clean"]["mismatches"]==0
        assert max(meta["checks"])<1.e-8 and meta["sealed"]<time.time()
    return meta


def blind():
    finished(140)
    meta=finished(141)
    assert meta["arms"]==["base","rp"]
    out=[]
    for c in (0,1):
        z=get(OUT/"141"/f"out{c}.npz")
        orig=get(OUT.parent/"phase137"/"138"/f"outN{c}.npz")
        log=z["log"]
        assert np.array_equal(z["order"],list(orders()))
        assert np.array_equal(z["mask"],orig["mask"])
        mask=z["mask"]
        assert np.array_equal(log[mask],orig["log"][mask])
        for k in ("post","final","same","prior"):
            assert np.array_equal(z[k],orig["fresh" if k=="prior" else k][:,[0,2]])
        assert np.allclose(z["w"],orig["w"][:,[0,2]],rtol=0,atol=1.e-8)
        for j,s in np.ndindex(64,4):
            assert np.array_equal(z["priority"][j,s],priority(c,j,s))
        yes=log[...,6]==1
        alive=log[...,0]>=0
        clash=log[...,2]==1
        assert (log[~alive]==-1).all()
        assert np.array_equal(yes,alive&(~clash|(log[...,3:6].sum(-1)>=2)))
        assert not z["counts"][:,:,0].any()
        assert np.array_equal(z["counts"][:,:,1],(yes&mask).sum(-1))
        out.append(z)
    return out


def prepare():
    items=blind()
    assert not (OUT/"142"/"out0.npz").exists()
    assert not (OUT/"probe.npz").exists()
    z=get(OUT.parent/"phase131"/"events.npz")
    rows,events=z["rows"],z["events"]
    sub=(rows[:,2]>=16)&(rows[:,2]<24)
    r,y=rows[sub],events[sub]
    assert set(r[:,2])==set(range(16,24)) and len(np.unique(r[:,:3],axis=0))==128
    _,back=np.unique(r[:,[0,1,2,4]],axis=0,return_inverse=True)
    assert (np.bincount(back.reshape(-1),weights=y)==1).all()
    np.savez_compressed(OUT/"probe.npz",rows=r,events=y)
    print("blind counts and eligible",[(int(z["counts"].sum()),int((z["log"][...,6]==1).sum())) for z in items])
    print("training probes",128,len(y))





def verify_choice(bl,gt):
    assert np.array_equal(bl["order"],gt["order"])
    assert np.array_equal(bl["bound"],gt["bound"])
    assert np.array_equal(gt["counts"],gt["chosen"].sum(-1))
    assert (gt["counts"]==gt["counts"][:,:,:1]).all()
    eligible=bl["log"][...,6]==1
    assert not (gt["chosen"]&~eligible[:,:,None,:]).any()
    probe=np.zeros((64,4,2,3),int)
    trials=np.zeros((64,4),int)
    positive=np.zeros_like(trials)
    for j,s in np.ndindex(64,4):
        ok=eligible[j,s]
        perm=bl["priority"][j,s]
        ids=[int(i) for i in perm[-1] if ok[i]]
        alts=[()]+[(i,) for i in ids]+list(combinations(ids,2))
        masks=[sum(2**i for i in alt) for alt in alts]
        table=gt["table"][j,s]
        assert set(np.flatnonzero(table[:,0]>=0))==set(masks)
        assert table.max()<=8 and (table[masks]>=0).all()
        diff=table[masks]-table[0]
        trials[j,s]=len(diff)-1
        positive[j,s]=np.sum(diff.sum(1)>0)
        # Logical checks use independent masks and filtering, rather than the GPU routine.
        good=np.flatnonzero(diff.sum(1)>0)
        if len(good)>0:
            for values in [diff.sum(1),(diff>0).sum(1),-(diff<0).sum(1),-np.asarray(list(map(len,alts)))]:
                good=good[values[good]==values[good].max()]
            best=good[0]
        else:
            best=0
        probe[j,s]=table[[0,masks[best]]]
        assert set(np.flatnonzero(gt["chosen"][j,s,0]))==set(alts[best])
        for i,v in enumerate(perm[:DRAWS]):
            pick=[int(k) for k in v if ok[k]][:len(alts[best])]
            assert set(np.flatnonzero(gt["chosen"][j,s,i+1]))==set(pick)
    return dict(probe=probe,trials=trials,positive=positive,eligible=eligible.sum(-1))


def sealed():
    left=blind()
    b=finished(141)
    g=finished(142)
    assert b["sealed"]<float((OUT/"142"/"run1.log").read_text().split()[1])<g["sealed"]
    assert g["arms"]==["gt"]+["draw"+str(i) for i in range(DRAWS)]
    items=[]
    for c,bl in enumerate(left):
        gt=get(OUT/"142"/f"out{c}.npz")
        pos=get(OUT/"141"/f"pos{c}.npz")
        other=get(OUT/"142"/f"pos{c}.npz")
        assert all(np.array_equal(v,other[k]) for k,v in pos.items())
        row=verify_choice(bl,gt)
        row.update(order=bl["order"],bound=bl["bound"],counts=np.concatenate([bl["counts"],gt["counts"]],axis=-1))
        for k in ("fresh","prior","same","post","final","near"):
            length=len(pos["old" if k in ("post","final","near") else k])
            packed=gt[k] if k=="near" else np.concatenate([bl[k],gt[k]],axis=1)
            row[k]=np.unpackbits(packed,axis=-1,count=length,bitorder="little").astype(bool)
            if k in ("fresh","prior","same","final"):
                idle=row["counts"][:,:,2].sum(-1)==0
                assert (row[k][idle,2:]==row[k][idle,:1]).all()
        for j in range(64):
            assert (row["post"][j,:,:row["bound"][j,4]]==row["post"][j,:1,:row["bound"][j,4]]).all()
            for s in range(4):
                lo,hi=row["bound"][j,[s+1,s+4]]
                u=row["near"][j,s]
                assert not u[:,:lo].any() and not u[:,hi:].any()
                if not row["counts"][j,s,2]:
                    assert np.array_equal(u[0],u[1])
        items.append((row,pos))
    return items

if __name__=="__main__":
    prepare()
