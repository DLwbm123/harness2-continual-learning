"""Descriptive diagnostics on the fixed public records. Never used as selection inputs."""
import json
import numpy as np
from report import P, METHODS, interval


def diagnose(c):
    with np.load(P/f"group{c}.npz", allow_pickle=False) as f:
        r = {k:f[k] for k in f.files}
    end, post = r["final"].astype(int), r["post"].astype(int)
    order = r["order"]
    out = {}
    for name, ids in METHODS.items():
        v = end[:,ids,:7] - post[:,ids,:7]
        out[name] = dict(up=float((v>0).mean()*100), down=float((v<0).mean()*100))
    # Eligible first five vs the rest. Compare on identical task/position pairs.
    for key, places in (("eligible",np.arange(5)),("other",np.arange(5,8)),("all_tasks",np.arange(8))):
        z = {}
        for name in ("delay","random","immediate"):
            d = end[:,0] - end[:,METHODS[name]].mean(1)
            per = np.array([d[:,places][order[:,places]==t].mean()*100 for t in range(8)])
            drop = (per.sum()-per)/7
            z[name] = dict(task=per.tolist(), ci=interval(per), leave_one_out=drop.tolist(),
                           wins_ties_losses=[int((per>0).sum()),int((per==0).sum()),int((per<0).sum())])
        out[key] = z
    # On the same final history, swap only one group of six. A later task
    # may have influenced other frozen decisions, never this source's score.
    pair = r["paired"][:,:,1].astype(float)
    diff = (pair[:,:,25] - pair[:,:,26])*100/48.
    k = np.arange(8)[None,:] - np.arange(5)[:,None]
    categories = {"earlier": k<0,"self": k==0,"probes": (k>0)&(k<=3),"future": k>3}
    pieces = {}
    for key, mask in categories.items():
        part = diff[:,mask]
        pieces[key] = dict(pairs_per_order=int(mask.sum()), delta=float(part.mean()),
                           contribution=float(part.sum(1).mean()/40.))
    assert np.isclose(sum(v["contribution"] for v in pieces.values()),diff.mean())
    out["same_path"] = pieces
    s = r["scores"][:,0].mean(3)
    selected = r["masks"][:,0]
    late = np.diagonal(r["scores"][:,0],axis1=2,axis2=3).mean(-1)
    ref = np.argsort(np.argsort(-late,axis=2,kind="stable"),axis=2,kind="stable")<6
    truth = (pair[:,:,1:25]-pair[:,:,:1]).mean(-1) * 100/48.
    swap = {}
    for name, flags in (("new_only",selected&~ref),("old_only",ref&~selected),("both",ref&selected)):
        actual = truth[flags]
        swap[name] = dict(n=len(actual), positive=float((actual>0).mean()),negative=float((actual<0).mean()),
                          final_marginal=float(actual.mean()), worst_proxy=float(s.min(2)[flags].mean()))
    out["swap"] = swap
    return out


if __name__ == "__main__":
    result = [diagnose(c) for c in range(2)]
    for i,d in enumerate(result):
        print(i,"changes",d["persist"],d["delay"],d["immediate"])
        for k,z in d["all_tasks"].items():
            print(k,z["wins_ties_losses"],np.round(z["leave_one_out"],3))
        print(d["same_path"])
        print(d["swap"])
    (P/"diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
