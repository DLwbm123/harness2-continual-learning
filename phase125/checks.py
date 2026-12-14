"""Independent aggregation checks and post-hoc localization. These never feed back into training."""
import json
import numpy as np
from report import P, METHODS, independent_scores, pick, blocked, interval


def compare_archive(c, z):
    # Fixed controls kept from the previous pilot. No old outcome enters a new selection.
    ref = P.parents[1]/"phase123"/"recorded"/f"group{c-2}.npz"
    indices = ([4,5,6,7,8,9,10,11,12],[0,1,9,2,3,4,5,10,11])
    with np.load(ref,allow_pickle=False) as prior:
        assert np.array_equal(prior["order"],z["order"])
        audit = {}
        for key in ("masks","post","final","stopped"):
            x,y = z[key][:,indices[0]], prior[key][:,indices[1]]
            assert x.shape == y.shape
            audit[key] = dict(total=int(x.size), differences=int((x!=y).sum()))
    return audit


def diagnostics(c,report):
    with np.load(P/f"group{c}.npz",allow_pickle=False) as f:
        z = {k:f[k] for k in f.files}
    y,p = z["final"], z["post"]
    out = {}
    if c >= 2:
        out["old_comparison"] = compare_archive(c,z)
    for k,ids in METHODS.items():
        assert np.isclose(report["final"]["values"][k][0], y[:,ids].mean()*100)
        assert np.isclose(report["retention"]["values"][k][0],
                          100*(y[:,ids,:7].mean()-p[:,ids,:7].mean()))
        assert np.isclose(report["fresh"]["values"][k][0], z["stopped"][:,ids].mean()*100)
    out["sensitivity"] = {}
    for k in ("persist","immediate","random","retention","plasticity","raw_joint"):
        arr = np.array(report["final"]["contrasts"][k]["task"])
        out["sensitivity"][k] = dict(wins=int((arr>0).sum()),losses=int((arr<0).sum()),
                                     without=((arr.sum()-arr)/7).tolist())
    # Exploratory contrasts only, using exactly the paired task differences of the main analysis.
    comp = report["final"]["contrasts"]
    out["vs_uniform"] = {
        k: interval(np.subtract(comp["random"]["task"], comp[k]["task"] if k != "joint" else 0))
        for k in METHODS if k not in ("random","skip","all")
    }
    out["retention_vs"] = {
        k: interval(np.subtract(comp[k]["task"], comp["retention"]["task"]))
        for k in ("immediate","persist","random","plasticity")
    }
    # Localize the same-history end effect by position relative to the source.
    n = y.shape[-1]
    old = z["at_end"].astype(float)
    diff = (old[:,:,1:25] - old[:,:,:1]) * (100./n)
    v = independent_scores(z,0)
    src = np.stack([diff[:,i,:,i] for i in range(5)],axis=1)
    past = np.stack([diff[:,i,:,:i].mean(-1) for i in range(1,5)],axis=1)
    later = np.stack([diff[:,i,:,i+1:].mean(-1) for i in range(5)],axis=1)
    other = np.stack([np.delete(diff[:,i],i,axis=-1).mean(-1) for i in range(5)],axis=1)
    out["old_breakdown"] = {}
    for name in ("retention","plasticity","joint"):
        m = pick(v[name])
        out["old_breakdown"][name] = dict(
            source=blocked((m*src).sum(2)/6-src.mean(2),z["order"][:,:5]),
            earlier=blocked((m[:,1:]*past).sum(2)/6-past.mean(2),z["order"][:,1:5]),
            later=blocked((m*later).sum(2)/6-later.mean(2),z["order"][:,:5]),
            non_source=blocked((m*other).sum(2)/6-other.mean(2),z["order"][:,:5]))
    # Exposure counts include repeated items across alternative orderings.
    out["new_turnovers"] = {}
    for name,ids in METHODS.items():
        old_pred = p[:,ids,:7]
        new_pred = y[:,ids,:7]
        out["new_turnovers"][name] = dict(corrected=float((~old_pred & new_pred).mean()*100),
                                           lost=float((old_pred & ~new_pred).mean()*100))
    return out


if __name__=="__main__":
    result = json.loads((P/"summary.json").read_text())
    audit = [diagnostics(c,s) for c,s in enumerate(result["groups"])]
    for c,g in enumerate(audit):
        print(c,g["old_breakdown"]["retention"],g["new_turnovers"]["joint"])
        if c >= 2:
            print(g["old_comparison"])
    (P/"checks.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
