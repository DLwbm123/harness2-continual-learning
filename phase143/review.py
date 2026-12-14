"""Audit blind and supervised learning separately, without using evaluation labels."""
import sys
from pathlib import Path
import time
import json
from itertools import combinations
import numpy as np
from config import BLIND,SUP,NAMES,POOLS
from grammar import destinations

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/"runs"/"phase143"
PREV=OUT.parent/"phase140"
PUB=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase140"))
from audit import get,orders


def job(n):
    d=OUT/str(n)
    assert (d/"exit1").read_text().strip()=="0"
    meta=json.loads((d/"complete.json").read_text())
    if n>143:
        assert tuple(meta["arms"])==(SUP if n==145 else BLIND)
        assert meta["has_probe"]==(n==145)
        assert meta["clean"]["mismatches"]==0 and max(meta["checks"])<1.e-8
        assert meta["sealed"]<time.time()
    return meta


def blind():
    job(143)
    job(144)
    out=[]
    for c in range(2):
        z=get(OUT/"144"/f"out{c}.npz")
        ref=get(PREV/"141"/f"out{c}.npz")
        assert np.array_equal(z["order"],list(orders()))
        for k in ("order","bound"):
            assert np.array_equal(z[k],ref[k])
        mask=ref["mask"]&(ref["log"][...,6]==1)
        assert (z["chosen"][:,:,1:]==mask[:,:,None,:]).all()
        assert not z["chosen"][:,:,0].any()
        assert np.array_equal(z["counts"],z["chosen"].sum(-1))
        for k in ("prior","fresh","same","post","final"):
            assert np.array_equal(z[k][:,:2],ref[k])
        assert np.allclose(z["w"][:,:2],ref["w"],rtol=0,atol=1.e-8)
        assert np.array_equal(z["generation"][...,0],mask.sum(-1))
        out.append((z,ref))
    assert sum(z["counts"][...,4].sum() for z,_ in out)==416
    return out


def prepare():
    z=blind()
    assert not (OUT/"145"/"out0.npz").exists()
    # Use the exact same 128 training probes as the previous round.
    subset=get(PREV/"probe.npz")
    rows,y=subset["rows"],subset["events"]
    assert set(rows[:,2])==set(range(16,24)) and len(np.unique(rows[:,:3],axis=0))==128
    assert y.dtype==bool and set(subset)=={"rows","events"}
    np.savez_compressed(OUT/"probe.npz",**subset)
    print("blind arms",BLIND,"accepted",sum(x["counts"][...,4].sum() for x,_ in z))
    print("generation",[x["generation"].sum((0,1)).tolist() for x,_ in z])

def gt_check(ref,g):
    assert np.array_equal(g["order"],ref["order"])
    assert np.array_equal(g["bound"],ref["bound"])
    assert np.array_equal(g["counts"],g["chosen"].sum(-1))
    assert np.array_equal(g["chosen"][:,:,0],g["chosen"][:,:,1])
    active=ref["log"][...,6]==1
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


def bank_usage(ref,bl,g,c):
    data=json.loads((OUT/"blind.json").read_text())
    specs=[data["train"][str(i)] for i in data["tasks"][c]]
    rows=get(OUT/"143"/"bank.npz")["rows"]
    mapping={tuple(row[:6]):row[6:] for row in rows}
    assert np.array_equal(bl["scene"],g["scene"])
    totals={}
    for name,run,col in (("rule",bl,4),("gt_fixed",g,1),("gt_rule",g,2)):
        unique=set()
        unique_pairs=set()
        unique_prompts=set()
        n=0
        service=family=intent=0
        for j,s in np.ndindex(64,4):
            order=run["order"][j]
            src=order[s]
            dest=destinations(specs,src,order[s+1:s+4].tolist())
            assert np.array_equal(run["scene"][j,s],dest)
            assert src not in dest and len(set(dest))==2
            assert all(specs[u]!=specs[src] for u in dest)
            tally=np.zeros(8,int)
            for i in np.flatnonzero(run["chosen"][j,s,col]):
                k,y=ref["log"][j,s,i,:2]
                unique.add((src,k))
                n+=1
                changed=False
                tally[0]+=1
                for u in dest:
                    a,b=specs[src],specs[u]
                    service+=a["service"]!=b["service"]
                    family+=a["service"].split("_")[0]!=b["service"].split("_")[0]
                    intent+=a["intent"]!=b["intent"]
                    for h in (0,1):
                        row=mapping[c,src,k,u,0,h]
                        neutral=mapping[c,src,k,u,1,h]
                        assert row[6]==y
                        unique_pairs.add(tuple(row[:2]))
                        unique_prompts.update(row[:2])
                        changed|=not np.array_equal(row[:2],neutral[:2])
                        tally[1:7]+=[1,row[2],row[3]>0,row[4],row[5],row[7]]
                tally[7]+=int(changed)
            if name!="gt_fixed":
                assert np.array_equal(tally,run["generation"][j,s,[0,1,2,3,4,5,9,6]])
        totals[name]=dict(sources=len(unique),writes=n,destinations=n*2,
            other_service=service,other_family=family,other_intent=intent,
            unique_pairs=len(unique_pairs),unique_prompts=len(unique_prompts))
    return totals


def sealed():
    blind_data=blind()
    left,right=job(144),job(145)
    assert left["sealed"]<float((OUT/"145"/"run1.log").read_text().split()[1])<right["sealed"]
    all_rows=[]
    for c,(b,ref) in enumerate(blind_data):
        g=get(OUT/"145"/f"out{c}.npz")
        gt=get(PREV/"142"/f"out{c}.npz")
        assert np.array_equal(g["chosen"][:,:,0],gt["chosen"][:,:,0])
        assert np.allclose(g["w"][:,0],gt["w"][:,0],rtol=0,atol=1.e-8)
        for key in ("fresh","prior","same","post","final"):
            assert np.array_equal(g[key][:,0],gt[key][:,0])
        pos=get(OUT/"144"/f"pos{c}.npz")
        other=get(OUT/"145"/f"pos{c}.npz")
        assert all(np.array_equal(v,other[k]) for k,v in pos.items())
        row=gt_check(ref,g)
        row.update(order=b["order"],bound=b["bound"],counts=np.concatenate([b["counts"],g["counts"]],2),
                   generation=np.stack([b["generation"],g["generation"]],2))
        for k in ("new","fresh","prior","same","post","final","near"):
            n=len(pos["old" if k in ("post","final","near") else k])
            a=np.stack([b[k],g[k]],2) if k=="near" else np.concatenate([b[k],g[k]],1)
            row[k]=np.unpackbits(a,axis=-1,count=n,bitorder="little").astype(bool)
        for j in range(64):
            assert (row["post"][j,:,:row["bound"][j,4]]==row["post"][j,:1,:row["bound"][j,4]]).all()
            for s in range(4):
                lo,hi=row["bound"][j,[s+1,s+4]]
                u=row["near"][j,s]
                assert not u[...,:lo].any() and not u[...,hi:].any()
                for i,a in enumerate((4,7)):
                    if not row["counts"][j,s,a]:
                        assert np.array_equal(u[i,0],u[i,1])
        all_rows.append((row,pos,bank_usage(ref,b,g,c)))
    return all_rows


if __name__=="__main__":
    prepare()
