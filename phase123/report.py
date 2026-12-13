"""Public numerical replay. Repeated orderings are always paired within the same task."""
import json
from pathlib import Path
import numpy as np
from schedule import ARMS, SCORED, orders, random_masks

P = Path(__file__).resolve().parent / "recorded"
BOOT = np.random.default_rng(123570).integers(8, size=(4000,8))
METHODS = {
    "persist":[0], "delay":[1], "random":[2,3,4,5], "mean":[6], "last":[7],
    "positive":[8], "immediate":[9], "skip":[10], "all":[11]
}


def interval(vals):
    assert vals.shape == (8,) and np.isfinite(vals).all()
    a,b = np.quantile(vals[BOOT].mean(1), [.025,.975])
    return [float(vals.mean()), float(a), float(b)]


def dialogue_interval(rows):
    assert rows.shape == (8,48)
    known = np.random.default_rng(123571)
    values = np.zeros(4000)
    for a in rows:
        values += a[known.integers(48,size=(4000,48))].mean(1)/8
    return [float(rows.mean()), *np.quantile(values,[.025,.975]).tolist()]


def alignment(values, order, window):
    # Each service appears the same number of times at each arrival position.
    assert values.shape == (64,12,len(window),48)
    out = np.zeros((8,12,48))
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
        if k == "persist":
            continue
        delta = groups["persist"] - z
        v = values[:,0].astype(float) - values[:,METHODS[k]].mean(1)
        o = 100.*v.mean((1,2))
        assert np.isclose(o.mean(),delta.mean())
        contrasts[k] = dict(ci=interval(delta.mean(1)), task=delta.mean(1).tolist(),
                            ring=o.reshape(4,16).mean(1).tolist(),
                            orders=[int((o>0).sum()),int((o==0).sum()),int((o<0).sum())])
        if k in ("random","delay","skip","all"):
            contrasts[k]["within_task"] = dialogue_interval(delta)
    return dict(values=out, contrasts=contrasts)


def identities(row, c):
    m, s = row["masks"], row["scores"]
    assert m.shape == (64,12,5,24) and m.dtype == bool
    assert s.shape == (64,5,5,3,3,24) and np.isfinite(s).all()
    assert np.array_equal(row["order"], np.array(list(orders())))
    assert (m[:, :8].sum(-1)==6).all() and (m[:,9].sum(-1)==6).all()
    assert (m[:,8].sum(-1)<=6).all() and not m[:,10].any() and m[:,11].all()
    assert np.array_equal(m[:,2:6],np.stack([random_masks(c,n).transpose(1,0,2) for n in range(64)]))
    # Reconstruct independently of the selection routine used by the GPU process.
    for name, j in zip((*SCORED,"immediate"),(0,1,6,7,8,9)):
        if j == 9:
            r = row["local"]
        else:
            d = s[:,SCORED.index(name)]
            avg = d.mean(3)
            if j == 1:
                r = np.diagonal(d,axis1=2,axis2=3).mean(-1)
            elif j == 6:
                r = avg.mean(2)
            elif j == 7:
                r = avg[:,:,2]
            else:
                r = avg.min(2)
        mask = np.argsort(np.argsort(-r,axis=2,kind="stable"),axis=2,kind="stable")<6
        if j == 8:
            mask &= r>0
        assert np.array_equal(mask,m[:,j])
    assert (row["final"][:,:,-1] == row["post"][:,:,-1]).all()
    assert (row["paired"][:,:,1,25] == row["final"][:,0].sum(-1)[:,None]).all()
    assert np.array_equal(row["paired"][:,-1,0],row["paired"][:,-1,1])
    assert np.array_equal(row["stopped"][:,10],row["final"][:,10,6:])
    # Skip always sees the same 64 anchors. All-write admits only the first
    # five sources, so match the eligible source set before comparing orders.
    for k in (10,11):
        perm = np.argsort(row["order"],axis=1)
        by_task = row["final"][np.arange(len(perm))[:,None],k,perm]
        reference = {}
        for order, outcomes in zip(row["order"],by_task):
            key = tuple(sorted(order[:5])) if k == 11 else ()
            expected = reference.setdefault(key, outcomes)
            assert np.array_equal(outcomes,expected)


def attribution(row):
    # Condition on the actual persist path. Each time, hold all other writes fixed.
    u = row["scores"][:,0]
    late = np.diagonal(u,axis1=2,axis2=3).mean(-1)
    mask = np.argsort(np.argsort(-late,axis=2,kind="stable"),axis=2,kind="stable") < 6
    selection = row["masks"][:,0]
    out = dict(overlap=float((selection&mask).sum(-1).mean()),
               actual_overlap=float((selection&row["masks"][:,1]).sum(-1).mean()),
               positive_mean=float(row["masks"][:,8].sum(-1).mean()),
               all_positive_rate=float((u.mean(3).min(2)[selection]>0).mean()))
    for j, name in enumerate(["decision","final"]):
        # The admission audit only uses the services already visited by that time.
        x = row["paired"][:,:,j].astype(float)
        values = np.stack([x[:,i,:,:4+i if j == 0 else 8].mean(-1) for i in range(5)],axis=1)*100./48
        y = values[:,:,1:25] - values[:,:,:1]
        a = (y*selection).sum(2)/6.
        b = (y*mask).sum(2)/6.
        q = values[:,:,25]-values[:,:,26]
        lift = a-y.mean(2)
        out[name] = dict(single=float(a.mean()), delayed=float(b.mean()), uniform=float(y.mean()),
                         diff_delay=float((a-b).mean()),diff_uniform=float(lift.mean()),
                         joint_diff=float(q.mean()), by_source=(a-b).mean(0).tolist(),
                         joint_by_source=q.mean(0).tolist(),
                         diff_delay_aged=float((a-b)[:,:3].mean()),joint_aged=float(q[:,:3].mean()),
                         positive_share=float((y[selection]>0).mean()),
                         negative_share=float((y[selection]<0).mean()))
    return out

def analyze(c):
    with np.load(P/f"group{c}.npz",allow_pickle=False) as f:
        z = {k:f[k] for k in f.files}
    identities(z,c)
    y, p, o = z["final"], z["post"], z["order"]
    retention = y[:,:,:7].astype(float) - p[:,:,:7]
    return dict(final=summary(y,o,list(range(8))),
                post=summary(p,o,list(range(8))),
                retention=summary(retention,o,list(range(7))),
                fresh=summary(z["stopped"],o,[6,7]),
                sources=summary(y[:,:,:5],o,list(range(5))),
                later=summary(y[:,:,5:],o,[5,6,7]),
                attribution=attribution(z), events=z["events"].sum(0).tolist())


def main():
    result = [analyze(c) for c in range(2)]
    for i,r in enumerate(result):
        print("group",i)
        for mode in ("final","post","retention","fresh","sources","later"):
            a = r[mode]
            print(mode,{k:round(v[0],3) for k,v in a["values"].items()})
            if mode in ("final","fresh"):
                for comp in ("delay","random","all","skip"):
                    b = a["contrasts"][comp]
                    print("  vs",comp,"CI", np.round(b["ci"],4), "rings",np.round(b["ring"],3))
        print("old", r["retention"]["values"]["persist"])
        print("mechanism",r["attribution"])
    passed = all(result[0]["final"]["contrasts"][k]["ci"][1] > 0
                 and result[1]["final"]["contrasts"][k]["ci"][0] > 0
                 for k in ("delay","random"))
    retains = all(r["retention"]["values"]["persist"][1] >= -1. for r in result)
    flags = dict(final_superiority=passed, retention=retains, both=passed and retains)
    print(flags)
    (P/"summary.json").write_text(json.dumps(dict(groups=result, decision=flags),
                                              indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
