"""Public paired replay. No input texts, states or weights required."""
import sys
from pathlib import Path
import json
import numpy as np
from settings import FRESH,PRIOR,SAME,OLD,DRAWS,NAMES

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase134"))
from analyze import orders,summarize

POOLS=dict(fresh=FRESH,prior=PRIOR[:8],extra=PRIOR[8:],same=SAME,final=OLD,post=OLD)


def verify(z,c):
    assert np.array_equal(z["order"],list(orders()))
    n=z["counts"]
    assert n.shape==(64,4,3+DRAWS) and (n>=0).all() and (n<=2).all()
    assert not n[...,0].any() and (n[...,2:]==n[...,2:3]).all()
    assert (n<=z["eligible"][...,None]).all()
    assert np.array_equal(z["trials"],z["eligible"]*(z["eligible"]+1)//2)
    active=n[...,2]>0
    assert np.array_equal(active,z["positive"]>0)
    assert (z["positive"]<=z["trials"]).all()
    assert z["probe"].shape==(64,4,2,3)
    assert z["near"].shape==(64,4,2,3,32)
    assert np.array_equal(active,(z["probe"][:,:,1]-z["probe"][:,:,0]).sum(-1)>0)
    assert not (z["near"][:,:,0][~active]!=z["near"][:,:,1][~active]).any()
    assert np.array_equal(z["post"][:,:,:4],np.broadcast_to(z["post"][:,:1,:4],z["post"][:,:,:4].shape))
    assert (z["post"][:,:,-1]==z["final"][:,:,-1]).all()
    with np.load(HERE.parent/"phase137"/"recorded"/f"N{c}.npz",allow_pickle=False) as old:
        for k,widths in POOLS.items():
            a=z[k]
            assert a.dtype==bool and a.shape==(64,3+DRAWS,len(widths),max(widths))
            ids=z["order"] if k in ("post","final") else np.tile(np.arange(len(widths)),(64,1))
            pad=np.arange(max(widths))>=np.array(widths)[ids][...,None]
            assert not a.transpose(0,2,3,1)[pad].any()
            idle=n[...,2].sum(-1)==0
            assert (a[idle,2:]==a[idle,:1]).all()
            if k!="fresh":
                assert np.array_equal(a[:,:2],old["fresh" if k=="prior" else k][:,[0,2]])
    ids=np.stack([z["order"][:,1+s:4+s] for s in range(4)],1)
    assert not (z["near"]&(np.arange(32)>=np.array(OLD)[ids][:,:,None,:,None])).any()


def outcomes(a):
    return dict(base=a[:,0],draw=a[:,3:].mean(1),rp=a[:,1],gt=a[:,2])


def compare(z,key):
    a=z[key].astype(float)
    widths=POOLS[key]
    order=z["order"] if key in ("post","final") else np.tile(np.arange(len(widths)),(len(a),1))
    data=outcomes(a)
    def stats(v,details=False):
        if len(widths)>1:
            return summarize(v,order,widths,details)
        row=v[:,0].mean(0)*100
        rng=np.random.default_rng(123571)
        sample=row[rng.integers(len(row),size=(4000,len(row)))].mean(1)
        return dict(mean=float(row.mean()),tasks=[float(row.mean())],within=np.quantile(sample,[.025,.975]).tolist())
    out=dict(score={k:stats(v)["mean"] for k,v in data.items()},
             gt_minus={k:stats(data["gt"]-data[k],True) for k in ("base","draw","rp")},
             draws=[stats(v)["mean"] for v in a[:,3:].transpose(1,0,2,3)],
             task_scores={k:stats(v)["tasks"] for k,v in data.items()})
    if key=="fresh":
        out["rp_minus_base"]=stats(data["rp"]-data["base"],True)
        # Retrospective diagnostics. All dialogues are retained in the primary estimate.
        d=data["gt"]-data["base"]
        by_dlg=d.mean(0)
        all_changes=[]
        for t,w in enumerate(widths):
            for i in range(w):
                if (d[:,t,i]!=0).any():
                    x=by_dlg[t,i]
                    other=(by_dlg[t].sum()-x)/(w-1)
                    without=out["gt_minus"]["base"]["mean"]+100*(other-by_dlg[t].sum()/w)/len(widths)
                    all_changes.append(dict(operation=t,corrected=int((d[:,t,i]>0).sum()),
                        lost=int((d[:,t,i]<0).sum()),points=float(100*x/w/len(widths)),
                        without_conversation=float(without)))
        out["affected"]=sorted(all_changes,key=lambda x:-abs(x["points"]))
    return out


def exposure(z):
    n=z["counts"][:,:,2]
    active=n>0
    ids=np.stack([z["order"][:,1+s:4+s] for s in range(4)],1)
    denom=np.asarray(OLD)[ids]
    hits=z["near"].sum(-1)
    probe=z["probe"]
    def detail(mask):
        near=(100*hits/denom[:,:,None,:])[mask].mean((0,2))
        delta=(hits[:,:,1]-hits[:,:,0])[mask]
        avg=(delta/denom[mask]).mean(-1)
        test=probe[mask].mean((0,2))*12.5
        return dict(probe_rate=test.tolist(),probe_net_count=int((probe[:,:,1]-probe[:,:,0])[mask].sum()),
                    near_rate=near.tolist(),near_gain=float(near[1]-near[0]),
                    near_wtl=[int((avg>1.e-9).sum()),int((abs(avg)<=1.e-9).sum()),int((avg< -1.e-9).sum())],
                    near_flips=[int((z["near"][:,:,1]&~z["near"][:,:,0])[mask].sum()),
                                int((z["near"][:,:,0]&~z["near"][:,:,1])[mask].sum())])
    return dict(windows=int(n.size),eligible=int(z["eligible"].sum()),searched=int(z["trials"].sum()),
                beneficial=int(z["positive"].sum()),active=int(active.sum()),counts=np.bincount(n.ravel(),minlength=3).tolist(),
                streams_written=int(active.any(1).sum()),gt_pairs=int(n.sum()),rp_pairs=int(z["counts"][:,:,1].sum()),
                all_windows=detail(np.ones_like(active)),written=detail(active))


def retention(z):
    p=outcomes(z["post"].astype(float))
    h=outcomes(z["final"].astype(float))
    a=z["order"]
    # First four tasks share identical immediate predictions, including across draws.
    return {k:dict(first4_lost=summarize(p[k][:,:4]*(1-h[k][:,:4]),a[:,:4],OLD)["mean"],
                   first4_fixed=summarize((1-p[k][:,:4])*h[k][:,:4],a[:,:4],OLD)["mean"],
                   first7_net=summarize((h[k]-p[k])[:,:7],a[:,:7],OLD)["mean"]) for k in NAMES}


def describe(z):
    return dict(pools={k:compare(z,k) for k in POOLS},exposure=exposure(z),retention=retention(z))


def rebuild():
    groups=[]
    for c in range(2):
        with np.load(P/f"group{c}.npz",allow_pickle=False) as f:
            z={k:f[k] for k in f}
        verify(z,c)
        groups.append(z)
    combined={k:np.concatenate([z[k] for z in groups]) for k in groups[0]}
    # Different cohorts have different same-operation dialogues; never pool those as paired users.
    avg={k:compare(combined,k) for k in ("fresh","prior","extra")}
    return dict(groups=[describe(z) for z in groups],combined=dict(shared=avg,exposure=exposure(combined)))


if __name__=="__main__":
    result=rebuild()
    print(result["combined"]["shared"]["fresh"]["score"])
    (P/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
