"""Post-hoc localization on frozen comparisons. These calculations cannot change a selection."""
from report import DATA, ci, sel, top6, rho, signs
import json
import numpy as np


def describe(c):
    with np.load(DATA/f"group{c}.npz", allow_pickle=False) as z:
        h = z["hits"].sum(-1)
        picked = z["masks"][:,0]
        orig = z["masks"][:,1]
        s = z["feedback"][:,:,0,1:] - z["feedback"][:,:,0,:1]
    d = h[:,:,1:25] - h[:,:,0:1]
    def lift(v, m=picked):
        return ci((sel(v, m)-v.mean(1))*100/48)
    near = d[:,1,:,1:4].mean(-1)
    far = d[:,1,:,4:].mean(-1)
    same_at_end = d[:,2,:,1:4].mean(-1)
    far_at_end = d[:,2,:,4:].mean(-1)
    # Optimistic access to a past score is strictly an offline comparator.
    early_full = top6(near)
    # Also report expectation across every way to break exact cutoff ties.
    def soft_top(x):
        cut = np.sort(x, axis=1)[:, -6, None]
        above = (x>cut).astype(float)
        ties = (x==cut)
        w = above + ties*((6-above.sum(1, keepdims=True))/ties.sum(1, keepdims=True))
        assert np.allclose(w.sum(1), 6.)
        return w
    oracle = soft_top(near)
    window = s[:,1:].mean(1)
    def counts(a):
        return dict(selection=signs(a[picked]), universe=signs(a))
    # Reversal changes which services are used in the three-task window.
    across = lambda x: rho(x[0::2],x[1::2])
    return dict(near=lift(near), far=lift(far), decay=lift(far-near),
                near_vs_local=ci((sel(near,picked)-sel(near,orig))*100/48),
                near_final=lift(same_at_end),far_final=lift(far_at_end),
                near_counts=counts(near),far_counts=counts(far),
                near_with_labels_far=ci(((oracle*far).sum(1)/6-far.mean(1))*100/48),
                near_with_labels_far_fixed_ties=lift(far,early_full),
                rho_early=rho(window,near),rho_late=rho(window,far),
                rho_near_late=rho(near,far),
                overlap=int((picked[0::2]&picked[1::2]).sum()),
                repeat=across(window), repeat_near=across(near), repeat_far=across(far),
                before_near=lift(d[:,0,:,1:4].mean(-1)),
                after_one=lift(d[:,1,:,1]), after_two=lift(d[:,1,:,2]), after_three=lift(d[:,1,:,3]),
                later_positive_among_early_wins=signs(far[(near>0)&picked]),
                zero_change_count=int((d[:,1,:,4:]==0).all(2).sum()),
                zero_net_count=int((d[:,1,:,4:].sum(2)==0).sum()))


if __name__ == "__main__":
    output = [describe(c) for c in range(2)]
    (DATA/"windows.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    for i, row in enumerate(output):
        print("group", i)
        for k,v in row.items():
            print(k, np.round(v, 4).tolist() if isinstance(v,list) else v)
