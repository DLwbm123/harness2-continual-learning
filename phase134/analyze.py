"""Reproduce all comparisons with NumPy from dialogue-level success flags only."""
from pathlib import Path
import json
import sys
from functools import lru_cache
import numpy as np
from arms import ARMS,FRESH,MATCHED,MASKS

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase125"))
from schedule import orders
ROUTES=("pairs","step")


@lru_cache(None)
def resamples(widths):
    k=len(widths)
    tasks=np.random.default_rng(123570).integers(k,size=(4000,k))
    rng=np.random.default_rng(123571)
    within=[rng.integers(n,size=(4000,n)) for n in widths]
    return tasks,within


def verify(z,m,c):
    order=z["order"]
    assert np.array_equal(order,list(orders()))
    assert z["fresh"].shape==(64,len(ARMS),5,64)
    assert z["final"].shape==z["post"].shape==(64,len(ARMS),8,32)
    assert z["novel"].shape==(64,3,32)
    assert z["masks"].shape==(64,3,4,8)
    assert (z["masks"].sum(-1)==z["masks"][:,:1].sum(-1)).all()
    assert np.array_equal(z["masks"].sum(-1).transpose(0,2,1),z["stats"][...,0])
    assert (np.diff(z["stats"],axis=-1)<=0).all()
    assert np.isfinite(z["steps"]).all() and np.isfinite(z["norm"]).all()
    assert (z["steps"]>=0.).all() and not z["steps"][:,1:,-1].any()
    assert not z["fresh"][:,:,np.arange(64)>=np.array(FRESH)[:,None]].any()
    pad=np.arange(32)>=np.array(MATCHED)[order][...,None]
    assert not z["novel"].transpose(0,2,1)[pad[:,5]].any()
    with np.load(HERE.parent/"phase131"/"recorded"/f"{m}{c}.npz",allow_pickle=False) as ref:
        assert np.array_equal(ref["masks"][:,list(MASKS)],z["masks"])
        for key in ("final","post"):
            assert not z[key].transpose(0,2,3,1)[pad].any()
            assert np.array_equal(z[key][:,[0,3]],ref[key][:,[0,6]])
    assert (z["post"][:,:,:4]==z["post"][:,0:1,:4]).all()
    assert np.array_equal(z["post"][:,1:3,4],z["post"][:,10:12,4])
    assert np.array_equal(z["post"][:,:,-1],z["final"][:,:,-1])
    for j in range(64):
        if z["stats"][j,:,0,1].sum()==0:
            assert (z["fresh"][j,1:3]==z["fresh"][j,0]).all()
        if not z["stats"][j,0,0,1]:
            assert (z["novel"][j]==z["novel"][j,0]).all()
            assert (z["fresh"][j,10:]==z["fresh"][j,0]).all()


def summarize(data,order,widths=MATCHED,detail=False):
    # Average repetitions of the same dialogue before any bootstrap.
    assert data.shape==order.shape+(max(widths),)
    rows=np.zeros((len(widths),max(widths)))
    np.add.at(rows,order.ravel(),data.reshape(-1,max(widths)))
    seen=np.bincount(order.ravel(),minlength=len(widths))
    assert seen.min()==seen.max() and seen.min()>0
    rows*=100./seen[:,None]
    tasks=rows.sum(-1)/widths
    by_order=(100.*data.sum(-1)/np.array(widths)[order]).mean(1)
    assert np.isclose(tasks.mean(),by_order.mean())
    draws,within=resamples(widths)
    boot=tasks[draws].mean(1)
    out=dict(mean=float(tasks.mean()),tasks=tasks.tolist(),
             ci=np.quantile(boot,[.025,.975]).tolist(),
             ci975=np.quantile(boot,[.0125,.9875]).tolist())
    if detail:
        b=np.mean([row[ix].mean(1) for row,ix in zip(rows,within)],axis=0)
        out["within"]=np.quantile(b,[.025,.975]).tolist()
        out["win_tie_loss"]=[int((by_order>1.e-9).sum()),int((abs(by_order)<=1.e-9).sum()),
                             int((by_order< -1.e-9).sum())]
        out["leave_task_out"]=((tasks.sum()-tasks)/(len(widths)-1)).tolist()
        out["micro"]=float(rows.sum()/sum(widths))
        out["fixed_lost"]=[int((data>0).sum()),int((data<0).sum())]
        changed=np.zeros(rows.shape,dtype=bool)
        np.logical_or.at(changed,order.ravel(),(data!=0).reshape(-1,max(widths)))
        out["distinct_changed"]=int(changed.sum())
        out["distinct_up_down"]=[int((rows>0).sum()),int((rows<0).sum())]
    return out


def pool(data,order,widths):
    a={arm:data[:,i] for i,arm in enumerate(ARMS)}
    for arm in ROUTES:
        a[arm+"_random"]=.5*(a[arm+"_r0"]+a[arm+"_r1"])
    scores={name:summarize(v,order,widths)["mean"] for name,v in a.items()}
    result=dict(scores=scores)
    for arm,control in zip(ROUTES,("replay","unprojected")):
        refs=("base",arm+"_random","soft",control,"step" if arm=="pairs" else "pairs")
        result[arm]={k:summarize(a[arm]-a[k],order,widths,True) for k in refs}
    return result


def describe(z):
    o=z["order"]
    f,p,h,n=[z[k].astype(float) for k in ("fresh","post","final","novel")]
    fixed=np.tile(np.arange(5),(64,1))
    result=dict(fresh=pool(f,fixed,FRESH),matched=pool(h,o,MATCHED),post=pool(p,o,MATCHED))
    old=(h-p)[:,:,:7]
    result["old"]={ARMS[i]:summarize(old[:,i],o[:,:7]) for i in (0,1,2)}
    result["single"]={}
    for i,arm in enumerate(ROUTES,1):
        def window(a,j,left,right):
            return summarize(a[:,j,left:right]-a[:,0,left:right],o[:,left:right],detail=True)
        result["old"][arm+"_gain"]=window(old,i,0,7)
        result["old"][arm+"_final"]=window(h,i,0,7)
        result["single"][arm]=dict(post=window(p,i+9,4,5),after3=window(h,i+9,4,5),
                                   next=summarize((n[:,i]-n[:,0])[:,None],o[:,5:6],detail=True),
                                   fresh=summarize(f[:,i+9]-f[:,0],fixed,FRESH,True))
    result["exposure"]=dict(totals=z["stats"].sum((0,1)).tolist(),
                            sources=z["stats"][:,:,0,1].sum(0).tolist(),
                            mean_used=float(z["stats"][:,:,0,1].sum()/64),
                            mean_norm=z["norm"][:,-1].mean(0).tolist(),
                            changed=(z["norm"][:,-1]>1.e-9).sum(0).tolist(),
                            nonzero_steps=(z["steps"]>1.e-9).sum((0,1)).tolist())
    return result


def main():
    report={}
    for c in (0,1):
        group={}
        raw={}
        for m in "NSG":
            with np.load(P/f"{m}{c}.npz",allow_pickle=False) as data:
                z={k:data[k] for k in data.files}
            verify(z,m,c)
            group[m]=d=describe(z)
            raw[m]=z["fresh"].astype(float)
            for arm in ROUTES:
                a=d["fresh"][arm]["base"]
                print(m,c,arm,"vs base",np.round([a["mean"],*a["ci"]],3),
                      "vs random",round(d["fresh"][arm][arm+"_random"]["mean"],3))
        assert np.array_equal(raw["N"][:,0],raw["S"][:,0])
        for m in "SG":
            diff=raw[m]-raw["N"]
            group[m]["gain_vs_N"]={arm:summarize(diff[:,i]-diff[:,0],np.tile(np.arange(5),(64,1)),FRESH)
                                   for i,arm in enumerate(ROUTES,1)}
        report[str(c)]=group
    report["passed"]={k:all(report[c]["N"]["fresh"][k]["base"]["ci"][0]>0 for c in ("0","1"))
                      for k in ROUTES}
    print("stable no-GT improvement",report["passed"])
    (P/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
