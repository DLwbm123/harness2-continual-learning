"""Recompute paired effects using public dialogue-level flags."""
import json
from pathlib import Path
import sys
import numpy as np
from rules import NAMES,TRANSFER,OLD,SAME

HERE=Path(__file__).resolve().parent
P=HERE/"recorded"
sys.path.insert(0,str(HERE.parent/"phase134"))
from analyze import orders,summarize


def fixed(data,widths):
    return np.tile(np.arange(len(widths)),(len(data),1))


def verify(d,m,c):
    o=d["order"]
    assert np.array_equal(o,list(orders()))
    assert d["counts"].shape==d["norm"].shape==(64,4,8)
    assert not d["counts"][:,:,0].any() and (d["counts"]>=0).all()
    assert (d["counts"]<=d["counts"][:,:,1:2]).all()
    assert np.array_equal(d["counts"][:,:,2],d["counts"][:,:,3]+d["counts"][:,:,6])
    assert np.array_equal(d["counts"][:,:,7],d["counts"][:,:,1]-d["counts"][:,:,6])
    assert not d["norm"][:,:,0].any() and np.isfinite(d["norm"]).all()
    for k,widths in (("fresh",TRANSFER),("extra",(70,)),("same",SAME),("post",OLD),("final",OLD)):
        y=d[k]
        assert y.dtype==bool and y.shape==(64,len(NAMES),len(widths),max(widths))
        idx=o if k in ("post","final") else fixed(y,widths)
        mask=np.arange(max(widths))>=np.asarray(widths)[idx][...,None]
        assert not y.transpose(0,2,3,1)[mask].any()
        for j in range(64):
            if d["counts"][j,:,6].sum()==0:
                assert np.array_equal(y[j,3],y[j,2]) and np.array_equal(y[j,6],y[j,0])
            if np.array_equal(d["counts"][j,:,1],d["counts"][j,:,2]):
                assert np.array_equal(y[j,1],y[j,2])
    assert np.array_equal(d["post"][:,:,-1],d["final"][:,:,-1])
    assert (d["post"][:,:,:4]==d["post"][:,:1,:4]).all()
    prior="N" if m=="O" else m
    with np.load(HERE.parent/"phase134"/"recorded"/f"{prior}{c}.npz",allow_pickle=False) as z:
        for k,v in (("post","post"),("final","final"),("same","fresh")):
            assert np.array_equal(d[k][:,:2],z[v][:,:2])


def single(data):
    rows=100.*data[:,0].mean(0)
    rng=np.random.default_rng(123571)
    index=rng.integers(len(rows),size=(4000,len(rows)))
    return dict(mean=float(rows.mean()),within=np.quantile(rows[index].mean(1),[.025,.975]).tolist(),
                distinct_changed=int(np.any(data!=0,axis=0).sum()),
                distinct_up_down=[int((rows>0).sum()),int((rows<0).sum())])


def pool(data,order,widths):
    arms={name:data[:,i] for i,name in enumerate(NAMES)}
    def effect(delta):
        return summarize(delta,order,widths,True) if len(widths)>1 else single(delta)
    counts=np.array(widths)[order]
    scores={k:float((100.*v.sum(-1)/counts).mean()) for k,v in arms.items()}
    d={k:effect(arms["gate"]-v) for k,v in arms.items() if k!="gate"}
    for name in d:
        assert abs(d[name]["mean"]-(scores["gate"]-scores[name]))<1.e-9
    return dict(scores=scores,over=d,agreement_only=effect(arms["veto"]-arms["base"]),
                conflicts_only=effect(arms["only"]-arms["base"]),
                all_over_base=effect(arms["all"]-arms["base"]))


def describe(d):
    o=d["order"]
    report={}
    for k,widths in (("fresh",TRANSFER),("extra",(70,)),("same",SAME),("post",OLD),("final",OLD)):
        y=d[k].astype(float)
        idx=o if k in ("post","final") else fixed(y,widths)
        report[k]=pool(y,idx,widths)
    b=d["final"][:,:,:7].astype(float)-d["post"][:,:,:7].astype(float)
    report["retention"]=pool(b,o[:,:7],OLD)
    report["use"]=dict(total=d["counts"].sum((0,1)).tolist(),
                       mean_norm=d["norm"][:,-1].mean(0).tolist(),
                       changed=(d["norm"][:,-1]>1.e-9).sum(0).tolist())
    return report


def main():
    totals={}
    for c in (0,1):
        by_mode={}
        data={}
        for m in "NOSG":
            with np.load(P/f"{m}{c}.npz",allow_pickle=False) as z:
                d={k:z[k] for k in z.files}
            verify(d,m,c)
            data[m]=d
            by_mode[m]=describe(d)
            values=by_mode[m]["fresh"]
            print(m,c,"scores",np.round(list(values["scores"].values())[:4],4),
                  "vs base",np.round(values["over"]["base"]["ci"],4),
                  "vs all",np.round(values["over"]["all"]["ci"],4))
        for k,widths in (("fresh",TRANSFER),("extra",(70,)),("same",SAME),("post",OLD),("final",OLD)):
            assert np.array_equal(data["N"][k][:,0],data["S"][k][:,0])
            idx=[0,1,3,4,5]
            assert np.array_equal(data["N"][k][:,idx],data["O"][k][:,idx])
            delta=data["O"][k][:,2].astype(float)-data["N"][k][:,2].astype(float)
            order=data["N"]["order"] if k in ("post","final") else fixed(delta,widths)
            by_mode["O"][k]["over_N"]=summarize(delta,order,widths,True) if len(widths)>1 else single(delta)
        totals[str(c)]=by_mode
    totals["passed"]=all(totals[c]["N"]["fresh"]["over"][control]["ci"][0]>0
                         for c in "01" for control in ("base","all"))
    print("stable gain",totals["passed"])
    (P/"summary.json").write_text(json.dumps(totals,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
