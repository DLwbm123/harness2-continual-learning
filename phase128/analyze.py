"""Reproduce all contrasts from public success flags. No server or dialogue data required."""
import sys
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase125"))
from report import interval,dialogue_interval
from schedule import orders

ARMS=("J00","J01","J10","J11")
CONTROL=("recent","retained","global","permuted")
HORIZONS=("now","after3","end","next_untrained")


def alignment(y,order):
    assert y.shape[:2]==order.shape and y.shape[-1]==32
    total=np.zeros((8,32))
    counts=np.bincount(order.ravel(),minlength=8)
    assert counts[0]>0 and (counts==counts[0]).all()
    np.add.at(total,order.ravel(),y.reshape(-1,32))
    return total*(100./counts[0])


def contrast(a,b,order):
    d=a.astype(float)-b
    agg=alignment(d,order)
    by_flow=d.mean((1,2))*100.
    assert np.isclose(agg.mean(),by_flow.mean())
    return dict(ci=interval(agg.mean(1)),within=dialogue_interval(agg),tasks=agg.mean(1).tolist(),
                orders=[int((by_flow>0).sum()),int((by_flow==0).sum()),int((by_flow<0).sum())],
                rings=by_flow.reshape(4,16).mean(1).tolist(),
                fixed_lost=[int((d>0).sum()),int((d<0).sum())],comparisons=int(d.size),
                changed_distinct_dialogues=int((alignment(d!=0,order)>0).sum()))


def verify(z):
    o=z["order"]
    assert np.array_equal(o,list(orders()))
    f=z["final"]
    p=z["post"]
    assert f.shape==p.shape==z["controls"].shape==(64,4,8,32)
    assert p.dtype==f.dtype==bool
    assert (p[:,:,0]==p[:,0:1,0]).all()
    assert np.array_equal(p[:,:,-1],f[:,:,-1])
    assert np.array_equal(f[:,::2,0],f[:,1::2,0])
    assert not z["effects"][:,0,1:].any()
    for s in range(1,5):
        assert np.array_equal(z["single"][:,s-1,0,0],p[:,0,s])
        assert np.array_equal(z["single"][:,s-1,2,0],f[:,0,s])
        assert np.array_equal(z["prior"][:,s-1,0,:s],f[:,0,:s])
        assert not z["prior"][:,s-1,:,s:].any()
    return z


def paired(y,o):
    assert y.shape==(64,4,8,32)
    j00,j01,j10,j11=y.swapaxes(0,1).astype(float)
    values={k:float(y[:,i].mean()*100) for i,k in enumerate(ARMS)}
    return dict(values=values,withdrawn=contrast(j10,j00,o),temporary=contrast(j01,j00,o),
                added_at_test=contrast(j11,j10,o),both=contrast(j11,j00,o),
                interaction=contrast(j11-j10,j01-j00,o))


def summarize(z):
    o=z["order"]
    y,p=z["final"],z["post"]
    final=paired(y,o)
    post=paired(p,o)
    early=y[:,:,:7].astype(float)-p[:,:,:7]
    retention={k:float(early[:,i].mean()*100) for i,k in enumerate(ARMS)}
    keep=contrast(early[:,2],early[:,0],o[:,:7])
    diag={}
    for k,name in enumerate(CONTROL):
        ctrl=z["controls"][:,k]
        diag[name]=dict(mean=float(ctrl.mean()*100),over_ordinary=contrast(ctrl,y[:,0],o),
                        teaching_advantage=contrast(y[:,2],ctrl,o))
    once={}
    for h,label in enumerate(HORIZONS):
        window=o[:,2:6] if h==3 else o[:,1:5]
        a,b=z["single"][:,:,h].transpose(2,0,1,3)
        once[label]=dict(without=float(a.mean()*100),taught=float(b.mean()*100),
                         **contrast(b,a,window))
    older=np.concatenate([z["prior"][:,s-1,:,:s] for s in range(1,5)],axis=2)
    window=np.concatenate([o[:,:s] for s in range(1,5)],axis=1)
    once["earlier_tasks_at_end"]=contrast(older[:,1],older[:,0],window)
    e=z["effects"][:,1:].sum((0,1))
    change=dict(fields=int(e[0]),modified=int(e[1]),mean_tv=float(e[2]/e[0]),argmax=int(e[3]),
                mean_weight_change=float(z["norm_change"].mean()))
    return dict(final=final,post=post,old_final_minus_post=retention,retention_difference=keep,
                controls=diag,once=once,teaching=change)

def main():
    stats={}
    for c in (0,1):
        records={}
        for m in ("N","G","S","pure"):
            with np.load(P/f"{m}{c}.npz",allow_pickle=False) as z:
                records[m]=verify(dict(z))
        n,g,s,pure=[records[m]["final"] for m in ("N","G","S","pure")]
        assert np.array_equal(n[:,0],s[:,0])
        assert np.array_equal(pure[:,:2],pure[:,2:])
        assert not records["pure"]["norm_change"].any()
        for k in ("post","final"):
            assert np.array_equal(records["pure"][k][:,:2],records["pure"][k][:,2:])
        o=records["N"]["order"]
        results={m:summarize(z) for m,z in records.items()}
        effects={}
        for m,a in (("G",g),("S",s),("pure",pure)):
            gain=a[:,2].astype(float)-a[:,0]
            ref=n[:,2].astype(float)-n[:,0]
            effects[m]=dict(level=contrast(a[:,2],n[:,2],o),gain_difference=contrast(gain,ref,o))
        results["vs_N"]=effects
        stats[c]=results
        for mode in records:
            b=results[mode]
            print(c,mode,"final",np.round(list(b["final"]["values"].values()),4),
                  "J10-J00",np.round(b["final"]["withdrawn"]["ci"],4),
                  "once",np.round([a["ci"][0] for a in b["once"].values()],4))
    stats["passed"]=all(stats[c]["N"]["final"]["withdrawn"]["ci"][1]>0 for c in (0,1))
    (P/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    print("passed",stats["passed"])


if __name__=="__main__":
    main()
