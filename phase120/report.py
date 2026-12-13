"""Recompute the paired comparisons from the small, public, numerical records."""
from pathlib import Path
import json
import numpy as np

DATA = Path(__file__).resolve().parent / "recorded"
BOOT = np.random.default_rng(12077).integers(9, size=(4000, 9))


def by_source(x):
    return np.asarray(x).reshape(9, 2).mean(1)


def ci(x):
    # x is in percent or percentage points, averaged over downstream tasks.
    v = by_source(x)
    assert np.isfinite(v).all()
    lo, hi = np.quantile(v[BOOT].mean(1), [.025, .975])
    return [float(v.mean()), float(lo), float(hi)]


def sel(y, m):
    assert y.shape == m.shape and (m.sum(1) == 6).all()
    return (y*m).sum(1) / 6.


def rank(v):
    return (v[:, None] > v).sum(1) + .5*(v[:, None] == v).sum(1)


def rho(x, y):
    pairs = [float(np.corrcoef(rank(a), rank(b))[0, 1]) for a,b in zip(x, y)
             if np.ptp(a) and np.ptp(b)]
    return dict(mean=float(np.mean(pairs)) if pairs else None, n=len(pairs))


def random_test(y, m, seed):
    # Preserve both orderings of each candidate when shuffling identities.
    rng = np.random.default_rng(seed)
    y = y.reshape(9, 2, 24)
    m = m.reshape(y.shape)
    obs = int(y[m].sum())
    ge = 0
    for _ in range(100):
        idx = rng.random((100, 9, 1, 24)).argsort(3)
        rand = np.take_along_axis(y[None], idx, 3)
        ge += int(((rand*m).sum((1, 2, 3)) >= obs).sum())
    return (1 + ge) / 10001.


def signs(v):
    return [int((v > 0).sum()), int((v == 0).sum()), int((v < 0).sum())]


def top6(x):
    m = np.zeros(x.shape, dtype=bool)
    np.put_along_axis(m, np.argsort(-x, axis=1, kind="stable")[:, :6], True, axis=1)
    return m


def analyze(path, c):
    with np.load(path, allow_pickle=False) as z:
        assert z["hits"].shape == (18,3,33,9,48) and z["hits"].dtype == bool
        h = z["hits"].sum(-1)
        feedback = z["feedback"]
        m = z["masks"]
        events = z["events"].sum(0).tolist()
        order = z["order"]
    assert np.array_equal(order[:, 0], np.repeat(np.arange(9), 2))
    assert all(sorted(r) == list(range(9)) for r in order)
    assert (m[:, 2:6].sum(1) == 1).all() and m[:, 6].all()
    assert (m[:, :6].sum(2) == 6).all()
    # Permutation reference uses integer counts, to handle exact ties correctly.
    d = h[:, :, 1:25] - h[:, :, 0:1]
    raw = d[:, 1, :, 4:].sum(2)
    y = raw * (100. / 240.)
    before = d[:, 0, :, 4:].sum(2) * (100. / 240.)
    old = (h[:, 2, :, 0] - h[:, 1, :, 0]) * (100. / 48.)
    v = feedback[:, :, :, 1:] - feedback[:, :, :, :1]
    delayed, local = v[:, 1:, 0].mean(1), v[:, 0, 0]
    assert np.array_equal(top6(delayed), m[:, 0]) and np.array_equal(top6(local), m[:, 1])
    assert np.array_equal(m[:, 7], ((v[:, 1:, 0] > 0).sum(1) >= 2) &
                          (delayed > v[:, 1:, 0].std(1, ddof=1)/np.sqrt(3.)))
    chosen, immediate = (sel(y, m[:, i]) for i in (0, 1))
    gap = chosen - y.mean(1)
    g2 = chosen - immediate
    across = dict(all=y.mean(1), immediate=immediate, delay=chosen,
                  delay_minus_random=gap, delay_minus_immediate=g2)
    single = {k: ci(x) for k, x in across.items()}
    single["permutation_p"] = random_test(raw, m[:, 0], 12090+c)
    single["source_lift"] = by_source(gap).tolist()
    single["source_vs_immediate"] = by_source(g2).tolist()
    single["rotation_lift"] = gap.reshape(9,2).mean(0).tolist()
    single["universe"] = signs(raw)
    single["rank_delay"] = rho(delayed, raw)
    single["rank_immediate"] = rho(local, raw)
    single["overlap"] = int((m[:, 0] & m[:, 1]).sum())
    single["distances"] = [ci(sel(z, m[:, 0]) - z.mean(1))
                           for z in (d[:, 1].transpose(2,0,1)*100/48)]
    single["chosen_on_proxy"] = ci(sel(delayed, m[:, 0])*100)
    single["pre_lift"] = ci(sel(before, m[:, 0])-before.mean(1))
    single["extra_learning"] = ci(gap - sel(before, m[:, 0])+before.mean(1))
    single["differential_retention"] = ci(sel(old[:, 1:25], m[:, 0]) - old[:, 0])
    single["delay_sign"] = signs(delayed)
    single["sign_table"] = [[int(((np.sign(delayed)==s) & (np.sign(raw)==r)).sum())
                             for r in (1,0,-1)] for s in (1,0,-1)]
    for i, name in [(0,"delay"), (1,"immediate"), (7,"gate")]:
        s = m[:, i]
        single[name+"_counts"] = signs(raw[s])
        single[name+"_n"] = s.sum(1).astype(int).tolist()
        single[name+"_micro"] = float(y[s].mean()) if s.any() else None
    single["gate_pass"] = int(m[:, 7].sum())
    single["gate_rejected"] = signs(raw[~m[:, 7]])
    ablation = {}
    for k, name in enumerate(("events", "first", "call")):
        z = v[:, 1:, k].mean(1)
        sel6 = top6(z)
        ablation[name] = dict(lift=ci(sel(y, sel6) - y.mean(1)), rho=rho(z, raw),
                              active=int(np.count_nonzero(z)), n=z.size)
    # The first stages for bundles are retrospective snapshots. Only distant
    # services and final deployments occur after the three-service choice window.
    pool = dict(skip=[0], delay=[25], immediate=[26], random=[27,28,29,30], all=[31], gate=[32])
    out = {}
    for label, values in (
            ("distant", h[:, 1, :, 4:].mean(2)), ("distant_pre", h[:, 0, :, 4:].mean(2)),
            ("last_all", h[:, 2].mean(2)), ("last_distant", h[:, 2, :, 4:].mean(2)),
            ("old_post", h[:, 1, :, 0]), ("old_final", h[:, 2, :, 0]),
            ("old_change", h[:, 2, :, 0] - h[:, 1, :, 0])):
        w = {k: values[:, ids].mean(1)*100/48 for k, ids in pool.items()}
        out[label] = {k: ci(z) for k,z in w.items()}
        for other in ("random", "immediate", "all", "skip"):
            out[label]["delay_minus_"+other] = ci(w["delay"] - w[other])
        out[label]["by_source"] = by_source(w["delay"] - w["random"]).tolist()
    return dict(single=single, joint=out, ablation=ablation, events=events)

def passes(reports):
    a, b = reports
    g = ["delay_minus_random", "delay_minus_immediate"]
    supported = (all(a["single"][k][1] > 0 and b["single"][k][0] > 0 for k in g)
                 and a["single"]["permutation_p"] < .05
                 and all(r["single"]["delay"][0] > 0 for r in reports))
    deploy = (all(a["joint"]["distant"][k][1] > 0 and b["joint"]["distant"][k][0] > 0
                  for k in ["delay_minus_random", "delay_minus_all"])
              and all(r["joint"]["old_change"]["delay"][1] >= -1 for r in reports))
    return dict(reliable=supported, deployment=supported and deploy)


def main():
    both = [analyze(DATA / f"group{c}.npz", c) for c in range(2)]
    for i, result in enumerate(both):
        print("group", i)
        s = result["single"]
        for name in ("all","immediate","delay","delay_minus_random","delay_minus_immediate",
                     "permutation_p","universe","delay_counts","immediate_counts","gate_counts",
                     "rank_delay","rank_immediate","source_lift","sign_table"):
            print(name, s[name])
        for name in ("distant", "last_all", "old_change"):
            print(name, {k: np.round(v[:3], 3).tolist() for k,v in result["joint"][name].items()
                         if k != "by_source"})
    flags = passes(both)
    print(flags)
    (DATA / "summary.json").write_text(json.dumps(dict(groups=both, decision=flags),
                                       indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
