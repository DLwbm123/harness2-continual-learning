"""Paired replay from anonymous success flags. Every operation receives identical weight."""
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase125"))
from schedule import orders
from policy import ARMS,JOINT

N=np.array([32,32,32,32,32,24,24,16])
DRAWS=np.random.default_rng(123570).integers(8,size=(4000,8))
rng=np.random.default_rng(123571)
WITHIN=[rng.integers(n,size=(4000,n)) for n in N]
NAMES=ARMS+("once",)


def verify(z,c):
    o=z["order"]
    assert np.array_equal(o,list(orders())) and np.array_equal(N,z["counts"])
    f,y=z["final"],z["post"]
    assert f.shape==y.shape==(64,13,8,32)
    padding=np.arange(32)>=N[o][...,None]
    assert not f.transpose(0,2,3,1)[padding].any() and not y.transpose(0,2,3,1)[padding].any()
    assert np.array_equal(f[:,:,-1],y[:,:,-1])
    assert (y[:,2:,:4]==y[:,0:1,:4]).all()
    assert np.array_equal(y[:,JOINT,4],y[:,-1,4])
    assert not z["effects"][:,:4,2:,1:].any()
    assert z["old"].shape==(64,4,3,4,8) and z["change"].shape==(64,4,3,2,3,8)
    assert np.max(abs(z["change"][:,:,:2,0,0]))<1.e-10
    assert np.isfinite(z["old"]).all() and np.isfinite(z["change"]).all()
    def rank(x):
        return np.array([sum(item>v for v in x)+sum(item==v for v in x)*.5 for item in x])
    def pick(x,allowed=range(8)):
        ids=sorted(allowed,key=lambda k:(-x[k],k))[:2]
        return np.array([k in ids for k in range(8)])
    for j in range(64):
        for s in range(4):
            out=np.zeros((len(ARMS),8),dtype=bool)
            out[[1,2,4]]=True
            for h,k in enumerate([3,5,11]):
                r=z["old"][j,s,h,:s+1].mean(0)
                a,b=z["change"][j,s,h]
                v=(b-np.maximum(a,0.)).mean(0)
                both=rank(r)+rank(v)
                out[k]=pick(both)
                if h==1:
                    out[6]=pick(both,[i for i in range(8) if r[i]>=0 and v[i]>1.e-8])
                    out[7]=pick(r,np.flatnonzero(r>0))
                    out[8]=pick(v,np.flatnonzero(v>1.e-8))
            for rep in range(2):
                ids=np.random.default_rng([13100,c,j,s,rep]).permutation(8)
                out[9+rep,ids[:out[6].sum()]]=True
            assert np.array_equal(out,z["masks"][j,:,s])
            if s==0 and not out[6].any():
                assert np.array_equal(f[j,0],f[j,-1]) and np.array_equal(*z["unseen"][j])
        if not z["masks"][j,JOINT].any():
            assert np.array_equal(f[j,0],f[j,JOINT]) and z["weight_change"][j]==0.


def aligned(data,order):
    assert data.shape==order.shape+(32,)
    result=np.zeros((8,32))
    np.add.at(result,order.ravel(),data.reshape(-1,32))
    n=np.bincount(order.ravel())
    assert (n==8*order.shape[1]).all()
    return result*100./n[:,None]


def summarize(data,order,detail=False):
    rows=aligned(data,order)
    tasks=rows.sum(-1)/N
    flow=(100.*data.sum(-1)/N[order]).mean(1)
    assert np.isclose(tasks.mean(),flow.mean())
    ci=[float(tasks.mean()),*np.quantile(tasks[DRAWS].mean(1),[.025,.975]).tolist()]
    report=dict(ci=ci,tasks=tasks.tolist(),rings=flow.reshape(4,16).mean(1).tolist(),
                orders=[int((flow>1.e-9).sum()),int((abs(flow)<=1.e-9).sum()),int((flow< -1.e-9).sum())])
    if detail:
        b=sum(row[ix].mean(1)/8 for row,ix in zip(rows,WITHIN))
        report["within"]=[ci[0],*np.quantile(b,[.025,.975]).tolist()]
        report["fix_loss"]=[int((data>0).sum()),int((data<0).sum())]
        report["distinct_changed"]=int((aligned(data!=0,order)>0).sum())
    return report


def describe(z):
    o=z["order"]
    results={}
    for key in ("post","final"):
        y=z[key].astype(float)
        groups={name:y[:,i] for i,name in enumerate(NAMES)}
        groups["random"]=.5*(y[:,9]+y[:,10])
        scores={k:summarize(v,o)["ci"][0] for k,v in groups.items()}
        d={k:summarize(groups["joint"]-v,o,True) for k,v in groups.items() if k!="joint"}
        results[key]=dict(scores=scores,over=d)
    f,p=z["final"].astype(float),z["post"].astype(float)
    def by_window(start,stop,v):
        return summarize(v[:,start:stop],o[:,start:stop],True)
    d=f[:,JOINT]-f[:,0]
    once=f[:,-1]-f[:,0]
    retention=f[:,:,:7]-p[:,:,:7]
    results["early"]=by_window(0,4,d)
    results["late"]=by_window(4,8,d)
    results["old"]={NAMES[k]:summarize(retention[:,k],o[:,:7]) for k in (0,1,4,JOINT)}
    results["retention"]=summarize(retention[:,JOINT]-retention[:,0],o[:,:7],True)
    results["single"]=dict(post=by_window(4,5,p[:,-1]-p[:,0]),after3=by_window(4,5,once),
                           previous=by_window(0,4,once),
                           next=summarize((z["unseen"][:,1].astype(float)-z["unseen"][:,0])[:,None],o[:,5:6],True))
    counts=z["masks"][:,JOINT].sum(2)
    results["selection"]=dict(histogram=np.bincount(counts.ravel(),minlength=3).tolist(),
                              sources=counts.sum(0).tolist(),per_flow=float(counts.sum(1).mean()),
                              used_flows=int((counts.sum(1)>0).sum()),weights_changed=int((z["weight_change"]>1.e-9).sum()),
                              mean_norm=float(z["weight_change"].mean()))
    results["exposure"]={}
    for k in range(len(ARMS)):
        n,mod,tv,flip=z["effects"][:,4:,k].sum((0,1))
        results["exposure"][ARMS[k]]=dict(n=int(n),changed=int(mod),mean_tv=float(tv/n),argmax=int(flip))
    for key,i,j in [("raw_ranking",3,2),("sparse",4,2),("filter_vs_base",4,0),("rank_vs_base",5,0),
                    ("row_vs_base",11,0),("lag",2,1)]:
        results[key]=summarize(f[:,i]-f[:,j],o)
    return results


def main():
    report={}
    for c in range(2):
        group={}
        data={}
        for m in ("N","S","G"):
            with np.load(P/f"{m}{c}.npz",allow_pickle=False) as z:
                q=dict(z)
            verify(q,c)
            data[m]=q["final"].astype(float)
            group[m]=describe(q)
            z=group[m]
            print(m,c,"base / direct / safe / joint",
                  np.round([z["final"]["scores"][k] for k in ("base","direct","lagged_safe","joint")],4),
                  "gain",np.round(z["final"]["over"]["base"]["ci"],4),
                  "after3",np.round(z["single"]["after3"]["ci"],4))
        assert np.array_equal(data["N"][:,0],data["S"][:,0])
        for m in ("S","G"):
            assert np.array_equal(data[m][:,2:4],data[m][:,4:6])
            diff=data[m]-data["N"]
            group[m]["vs_N"]=dict(level=summarize(diff[:,JOINT],q["order"]),
                                  gain=summarize(diff[:,JOINT]-diff[:,0],q["order"]))
        report[str(c)]=group
    report["passed"]=all(report[c]["N"]["final"]["over"]["base"]["ci"][1]>0 for c in ("0","1"))
    print("stable gain",report["passed"])
    (P/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
