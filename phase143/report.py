"""Reconstruct paired task estimates and immediate learning effects from anonymous hits."""
import json
from pathlib import Path
import sys
import numpy as np
from config import NAMES,POOLS,COMPARISONS

HERE=Path(__file__).resolve().parent
PUB=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase134"))
from analyze import orders,summarize


def check(z,c):
    assert np.array_equal(z["order"],list(orders()))
    n=z["counts"]
    assert n.shape==(64,4,8) and not n[...,0].any() and n.min()>=0 and n.max()<=2
    assert (n[:,:,1:5]==n[:,:,1:2]).all() and (n[:,:,5]==n[:,:,6]).all()
    assert (n<=z["eligible"][...,None]).all()
    assert np.array_equal(z["trials"],z["eligible"]*(z["eligible"]+1)//2)
    assert np.array_equal(z["positive"]>0,n[...,7]>0)
    assert np.array_equal((z["probe"][:,:,1]-z["probe"][:,:,0]).sum(-1)>0,n[...,7]>0)
    assert np.array_equal(z["generation"][...,0],n[:,:,[4,7]])
    assert np.array_equal(z["generation"][...,1],4*n[:,:,[4,7]])
    assert z["near"].shape==(64,4,2,2,3,32)
    ids=np.stack([z["order"][:,i+1:i+4] for i in range(4)],axis=1)
    pad=np.arange(32)>=np.array(POOLS["final"])[ids][:,:,None,None,:,None]
    assert not (z["near"]&pad).any()
    inactive=n[:,:,[4,7]]==0
    assert np.array_equal(z["near"][inactive][:,0],z["near"][inactive][:,1])
    assert (z["post"][:,:,:4]==z["post"][:,:1,:4]).all()
    assert (z["post"][:,:,-1]==z["final"][:,:,-1]).all()
    with np.load(HERE.parent/"phase140"/"recorded"/f"group{c}.npz",allow_pickle=False) as ref:
        for k,widths in POOLS.items():
            a=z[k]
            assert a.shape==(64,len(NAMES),len(widths),max(widths)) and a.dtype==bool
            ids=z["order"] if k in ("post","final") else np.tile(np.arange(len(widths)),(64,1))
            pad=np.arange(max(widths))>=np.asarray(widths)[ids][...,None]
            assert not a.transpose(0,2,3,1)[pad].any()
            if k!="new":
                assert np.array_equal(a[:,[0,1,5]],ref[k][:,[0,1,2]])
            for i in range(1,8):
                off=n[:,:,i].sum(1)==0
                assert np.array_equal(a[off,i],a[off,0])


def compare(z,k):
    v=z[k].astype(float)
    widths=POOLS[k]
    ids=z["order"] if k in ("post","final") else np.tile(np.arange(len(widths)),(len(v),1))
    data={name:v[:,j] for j,name in enumerate(NAMES)}
    def stats(x,detail=False):
        if len(widths)>1:
            return summarize(x,ids,widths,detail)
        return dict(mean=float(100*x.mean()),tasks=[float(100*x.mean())])
    basic={k:stats(a) for k,a in data.items()}
    diff={}
    for a,b in COMPARISONS:
        d=data[a]-data[b]
        out=stats(d,True)
        if k in ("new","fresh","prior") and b=="base" and a in ("rule","gt_rule"):
            rows=[]
            for t,m in enumerate(widths):
                for i in range(m):
                    changes=d[:,t,i]
                    if not changes.any():
                        continue
                    points=100*changes.mean()/m/len(widths)
                    rows.append(dict(task=t,up=int((changes>0).sum()),down=int((changes<0).sum()),
                        points=float(points),without_dialogue=float(out["mean"]+(out["tasks"][t]/len(widths)
                           -m*points)/(m-1)) if m>1 else None))
            out["affected"]=sorted(rows,key=lambda x:-abs(x["points"]))
        diff[a+"-"+b]=out
    return dict(score={name:s["mean"] for name,s in basic.items()},
                tasks={name:s["tasks"] for name,s in basic.items()},effects=diff)


def immediate(z):
    ids=np.stack([z["order"][:,i+1:i+4] for i in range(4)],1)
    denom=np.array(POOLS["final"])[ids]
    a=z["near"].sum(-1)
    out={}
    for j,name in enumerate(("rule","gt_rule")):
        active=z["counts"][:,:,(4,7)[j]]>0
        terms=z["generation"][:,:,j].sum((0,1))
        near=(100*a[:,:,j]/denom[:,:,None,:]).mean(-1)
        diff=(near[:,:,1]-near[:,:,0])[active]
        stats=dict(windows=active.size,accepted=int(active.sum()),writes=int(terms[0]),
            synthetic_pairs=int(terms[1]),swapped=int(terms[2]),with_other=int(terms[3]),
            followup=int(terms[4]),type_match=int(terms[5]),same_role=int(terms[9]),
            differs_generic=int(terms[6]),pair_joint_counts=terms[7:9].tolist(),
            pair_success=(100*terms[7:9]/terms[1]).tolist(),
            heldout=near[active].mean(0).tolist(),heldout_delta=float(diff.mean()),
            heldout_all_delta=float((near[:,:,1]-near[:,:,0]).mean()),
            heldout_counts=[int((diff>1.e-9).sum()),int((abs(diff)<=1.e-9).sum()),int((diff< -1.e-9).sum())])
        if j:
            probe=z["probe"][active]
            stats.update(probe=(probe.mean((0,2))*12.5).tolist(),combinations=int(z["trials"].sum()),
                         positive=int(z["positive"].sum()),
                         improved_tasks=np.bincount((probe[:,1]>probe[:,0]).sum(1),minlength=4).tolist())
        out[name]=stats
    return out


def retention(z):
    out={}
    for i,name in enumerate(NAMES):
        p,h=z["post"][:,i].astype(float),z["final"][:,i].astype(float)
        vals={}
        for k,x in (("lost",p*(1-h)),("fixed",(1-p)*h)):
            vals[k]=summarize(x[:,:4],z["order"][:,:4],POOLS["final"])["mean"]
        out[name]=vals
    return out


def rebuild():
    groups=[]
    for c in (0,1):
        with np.load(PUB/f"group{c}.npz",allow_pickle=False) as f:
            z=dict(f)
        check(z,c)
        groups.append(z)
    pooled={k:np.concatenate([g[k] for g in groups]) for k in groups[0]}
    out=[]
    for i,z in enumerate(groups+[pooled]):
        # Only genuinely shared dialogues get paired pooled intervals.
        pools={k:compare(z,k) for k in POOLS if i<2 or k in ("fresh","prior","extra","new")}
        out.append(dict(pools=pools,immediate=immediate(z),retention=retention(z)))
    return dict(groups=out[:2],combined=out[2])


if __name__=="__main__":
    d=rebuild()
    print(d["combined"]["pools"]["fresh"]["score"])
    (PUB/"summary.json").write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
