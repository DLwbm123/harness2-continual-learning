"""Public numerical replay. Repeated orderings are always paired within the same task."""
import json
from pathlib import Path
import numpy as np
from schedule import ARMS, orders, random_masks

P = Path(__file__).resolve().parent / "recorded"
BOOT = np.random.default_rng(123570).integers(8, size=(4000,8))
METHODS = {"joint":[0], "retention":[1], "plasticity":[2], "raw_joint":[3], "persist":[4],
           "delay":[5], "immediate":[6], "random":[7,8,9,10], "skip":[11], "all":[12]}


def interval(vals):
    assert vals.shape == (8,) and np.isfinite(vals).all()
    a,b = np.quantile(vals[BOOT].mean(1), [.025,.975])
    return [float(vals.mean()), float(a), float(b)]


def dialogue_interval(rows):
    assert rows.shape[0] == 8 and rows.shape[1] in (32,48)
    known = np.random.default_rng(123571)
    values = np.zeros(4000)
    for a in rows:
        values += a[known.integers(len(a),size=(4000,len(a)))].mean(1)/8
    return [float(rows.mean()), *np.quantile(values,[.025,.975]).tolist()]


def alignment(values, order, window):
    # Each service appears the same number of times at each arrival position.
    assert values.shape[:3] == (64,13,len(window))
    out = np.zeros((8,13,values.shape[-1]))
    for j,k in enumerate(window):
        np.add.at(out,order[:,k],values[:,:,j])
    for i in range(8):
        assert int((order[:,window] == i).sum()) == 8*len(window)
    return out * (100./(8*len(window)))


def summary(values, order, window):
    agg = alignment(values,order,window)
    groups = {k:agg[:,ids].mean(1) for k,ids in METHODS.items()}
    out = {k:interval(z.mean(1)) for k,z in groups.items()}
    contrasts = {}
    for k,z in groups.items():
        if k == "joint":
            continue
        delta = groups["joint"] - z
        v = values[:,0].astype(float) - values[:,METHODS[k]].mean(1)
        o = 100.*v.mean((1,2))
        assert np.isclose(o.mean(),delta.mean())
        contrasts[k] = dict(ci=interval(delta.mean(1)), task=delta.mean(1).tolist(),
                            ring=o.reshape(4,16).mean(1).tolist(),
                            orders=[int((o>0).sum()),int((o==0).sum()),int((o<0).sum())])
        if k in ("random","persist","retention","plasticity","immediate"):
            contrasts[k]["within_task"] = dialogue_interval(delta)
    return dict(values=out, contrasts=contrasts)


def ranks(x):
    # Average tie ranks without calling the learning-side function.
    return (
        (x[...,None,:] < x[..., :,None]).sum(-1) + .5*(x[...,None,:] == x[..., :,None]).sum(-1))


def pick(x):
    return np.argsort(np.argsort(-x,axis=-1,kind="stable"),axis=-1,kind="stable") < 6


def independent_scores(z, policy):
    old = z["old"][:,policy]
    r = np.stack([old[:,i,:i+1].mean(1) for i in range(5)],axis=1)
    a = z["change"][:,policy,:,0]
    b = z["change"][:,policy,:,1]
    p = (b-np.where(a>0,a,0.)).mean(2)
    raw = (b-a).mean(2)
    return dict(joint=ranks(r)+ranks(p), retention=r, plasticity=p, raw_joint=ranks(r)+ranks(raw), raw=raw)


def verify(z,c):
    y = z["final"]
    n = 32 if c<2 else 48
    assert y.shape == (64,13,8,n) and y.dtype==bool
    assert z["at_end"].shape == (64,5,28,8) and z["novel"].shape == (64,2,28,4)
    assert np.array_equal(z["order"],np.array(list(orders())))
    m = z["masks"]
    assert m.shape==(64,13,5,24) and (m[:,:11].sum(3)==6).all()
    assert not m[:,11].any() and m[:,12].all()
    for a,name in enumerate(ARMS[:4]):
        assert np.array_equal(m[:,a],pick(independent_scores(z,a)[name]))
    assert np.array_equal(m[:,4],pick(z["grid"][:,0].mean(3).min(2)))
    d = z["grid"][:,1]
    assert np.array_equal(m[:,5],pick((d[:,:,0,0]+d[:,:,1,1]+d[:,:,2,2])/3))
    assert np.array_equal(m[:,6],pick(z["local"]))
    assert np.array_equal(m[:,7:11],np.stack([random_masks(c%2,j).transpose(1,0,2) for j in range(64)]))
    assert np.array_equal(y[:,:,-1],z["post"][:,:,-1])
    assert (z["at_end"][:,:,25] == y[:,0].sum(-1)[:,None]).all()
    assert np.array_equal(z["stopped"][:,11],y[:,11,6:])
    # Equal sets of accepted observations imply the same final regression.
    perm = np.argsort(z["order"],axis=1)
    for k in (11,12):
        ref = {}
        for order,row in zip(z["order"],y[np.arange(len(perm))[:,None],k,perm]):
            key = tuple(sorted(order[:5])) if k==12 else ()
            assert np.array_equal(row,ref.setdefault(key,row))


def rho(x,y):
    a,b = [ranks(t) for t in (x,y)]
    a -= a.mean(-1,keepdims=True)
    b -= b.mean(-1,keepdims=True)
    den = np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
    scores = (a*b).sum(-1)[den>0]/den[den>0]
    return dict(mean=float(scores.mean()) if len(scores) else None, n=len(scores), total=den.size)


def blocked(values, ids):
    assert values.shape == ids.shape
    task = np.array([values[ids==i].mean() for i in range(8)])
    assert np.isclose(task.mean(),values.mean())
    return interval(task)


def attribution(z):
    # All scores derive from the joint history. Evaluate identical candidates for every ranking.
    value = independent_scores(z,0)
    n = z["final"].shape[-1]
    end = z["at_end"].astype(float)
    # Only source and tasks preceding the source, equal weights within each origin.
    old = np.stack([end[:,i,:,:i+1].mean(-1) for i in range(5)],axis=1)
    # Tasks 5 to 8 are strictly beyond the corresponding selection window.
    before,after = z["novel"].astype(float).transpose(1,0,3,2)
    out = {}
    for key, data in (("old",old),("pre",before),("post",after),("gain",after-before)):
        diff = (data[:,:,1:] - data[:,:,:1])*(100./n)
        q = diff.shape[1]
        ids = z["order"][:,:5] if key=="old" else z["order"][:,4:]
        singles = diff[:,:,:24]
        uniform = singles.mean(-1)
        part = dict(random=blocked(uniform,ids))
        for j,name in enumerate(("joint","retention","plasticity","raw")):
            score = value[name][:,:q]
            action = pick(score)
            chosen = (action*singles).sum(-1)/6
            comp = dict(chosen=blocked(chosen,ids), lift=blocked(chosen-uniform,ids),
                        rho=rho(score,singles), pct_positive=float((singles[action]>0).mean()*100),
                        pct_negative=float((singles[action]<0).mean()*100))
            if j < 3:
                comp["bundle"] = blocked(diff[:,:,24+j],ids)
            part[name] = comp
        left = pick(value["retention"][:,:q])
        right = pick(value["plasticity"][:,:q])
        part["R_minus_P"] = blocked(((left.astype(float)-right)*singles).sum(-1)/6,ids)
        out[key] = part
    out["overlap"] = float((pick(value["retention"]) & pick(value["plasticity"])).sum(2).mean())
    out["proxy_rho"] = rho(value["retention"],value["plasticity"])
    return out


def analyze(c):
    with np.load(P/f"group{c}.npz",allow_pickle=False) as f:
        z = {k:f[k] for k in f.files}
    verify(z,c)
    y,p,o = z["final"],z["post"],z["order"]
    diff = y[:,:,:7].astype(float)-p[:,:,:7]
    return dict(final=summary(y,o,list(range(8))),post=summary(p,o,list(range(8))),
                retention=summary(diff,o,list(range(7))),
                fresh=summary(z["stopped"],o,[6,7]),
                sources=summary(y[:,:,:5],o,list(range(5))),
                later=summary(y[:,:,5:],o,[5,6,7]),attribution=attribution(z),
                events=z["events"].sum(0).tolist(),
                losses={a:float((diff[:,ids]<0).mean()*100) for a,ids in METHODS.items()})


def decision(rows):
    main, repeat = rows
    def win(k):
        return (main["final"]["contrasts"][k]["ci"][1]>0 and
                repeat["final"]["contrasts"][k]["ci"][0]>0)
    def valid(name,key):
        a,b = [r["attribution"][key][name] for r in rows]
        return (a["lift"][1]>0 and b["lift"][0]>0 and
                all((r["rho"]["mean"] or 0)>0 for r in (a,b)))
    adopted = all(win(k) for k in ("persist","immediate","random"))
    stronger = all(win(k) for k in ("retention","plasticity"))
    retains = all(g["retention"]["values"]["joint"][1]>=-1. for g in rows)
    plast = valid("plasticity","gain") and all(
        g["attribution"]["post"]["plasticity"]["chosen"][0]>=0 for g in rows)
    return dict(superior=adopted, above_both_single=stronger, retention=retains,
                supported_R=valid("retention","old"), supported_P=plast,
                joint_and_retained=adopted and stronger and retains)


def main():
    result = [analyze(c) for c in range(4)]
    for i,r in enumerate(result):
        print("group",i)
        for mode in ("final","retention","fresh"):
            a = r[mode]
            print(mode,{k:round(v[0],3) for k,v in a["values"].items()})
        for comp in ("persist","immediate","random","retention","plasticity","all"):
            print("  vs",comp, np.round(r["final"]["contrasts"][comp]["ci"],3))
        print("old", np.round(r["retention"]["values"]["joint"],3))
        for metric,ranker in (("old","retention"),("gain","plasticity"),("pre","plasticity"),("post","plasticity")):
            d = r["attribution"][metric][ranker]
            print(metric,"chosen",round(d["chosen"][0],3),"lift",np.round(d["lift"],3),"rho",d["rho"])
    verdict = decision(result[:2])
    print(verdict)
    (P/"summary.json").write_text(json.dumps(dict(groups=result,decision=verdict),
                                              indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
