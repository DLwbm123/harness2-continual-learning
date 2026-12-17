"""Reproduce paired contrasts from anonymous released outcomes. No model or exam data needed."""

import json
import math
from pathlib import Path
import numpy as np

DEST = Path(__file__).resolve().parent / "recorded"
N_BOOT = 20000


def paired(values):
    """Average over fixed subjects and resample paired question effects within each subject."""
    arr = np.atleast_2d(np.asarray(values, dtype=np.int16))
    assert arr.shape[1] == 320
    rng = np.random.default_rng(292171)
    boot = np.zeros(N_BOOT)
    # Frequencies of observed effects suffice to resample paired differences exactly.
    for row in arr:
        effects, counts = np.unique(row, return_counts=True)
        boot += rng.multinomial(len(row), counts / len(row), size=N_BOOT) @ effects
    lo, hi = np.quantile(100 * boot / arr.size, [0.025, 0.975])
    return dict(
        pp=float(arr.mean() * 100),
        low=float(lo),
        high=float(hi),
        net=int(arr.sum()),
        n=int(arr.size),
    )


def switches(y, x):
    """Same underlying questions, y is the later or candidate checkpoint."""
    assert x.shape == y.shape
    gain = int(((x == 0) & (y == 1)).sum())
    loss = int(((x == 1) & (y == 0)).sum())
    assert int((y - x).sum()) == gain - loss
    return dict(gain=gain, loss=loss, **paired(y - x))


def main():
    raw = json.loads((DEST / "outcomes.json").read_text())
    train = json.loads((DEST / "training.json").read_text())
    keys = ["s0", "a", "b", "be", "c", "ce"]
    assert set(raw) == set(keys)
    result = dict(points={}, branches={}, comparison={})
    scores = {}
    for k in keys:
        assert [r["subject"] for r in raw[k]] == ["Anatomy", "Biochemistry", "Dental"]
        masks = [
            np.array([r[f] for r in raw[k]], dtype=np.int16) for f in ("ok", "invalid", "cap")
        ]
        y, bad, cap = masks
        assert all(z.shape == (3, 320) and np.isin(z, [0, 1]).all() for z in masks)
        assert (y * bad).sum() == 0
        scores[k] = y
        result["points"][k] = dict(
            correct=y.sum(1).tolist(),
            macro=float(y.mean() * 100),
            invalid=bad.sum(1).tolist(),
            capped=cap.sum(1).tolist(),
        )
    init = scores["s0"]
    first = scores["a"]
    for label, second, final in [("ordinary", "b", "c"), ("ewc", "be", "ce")]:
        middle = scores[second]
        end = scores[final]
        instant = np.stack([first[0], middle[1], end[2]])
        before = np.stack([init[0], first[1], middle[2]])
        assert np.array_equal(instant[2], end[2])
        old = instant[:2] - end[:2]
        result["branches"][label] = dict(
            immediate=instant.sum(1).tolist(),
            before=before.sum(1).tolist(),
            in_block=[switches(y, x) for y, x in zip(instant, before)],
            on_previous_after_B=switches(middle[0], first[0]),
            on_previous_after_C=switches(end[:2], middle[:2]),
            retention=switches(end[:2], instant[:2]),
            forgetting=paired(old),
            drop_per_old=[paired(v) for v in old],
            vs_frozen=switches(end, init),
            vs_frozen_by_subject=[switches(y, x) for y, x in zip(end, init)],
        )
    # Supplemental diagnostic. Net loss conflates previously correct answers lost
    # with new correct answers gained. Common baselines can also hide churn.
    for label, second, final in [("ordinary", "b", "c"), ("ewc", "be", "ce")]:
        immediate = np.stack([first[0], scores[second][1]])
        result["branches"][label]["retention_by_subject"] = [
            switches(y, x) for y, x in zip(scores[final][:2], immediate)
        ]
    vanilla = scores["c"]
    ewc = scores["ce"]
    old_v = np.stack([first[0], scores["b"][1]]) - vanilla[:2]
    old_e = np.stack([first[0], scores["be"][1]]) - ewc[:2]
    rescue = old_v - old_e
    result["comparison"] = dict(
        terminal=switches(ewc, vanilla),
        terminal_old=switches(ewc[:2], vanilla[:2]),
        terminal_per_subject=[switches(y, x) for y, x in zip(ewc, vanilla)],
        after_B=switches(scores["be"], scores["b"]),
        after_B_per_subject=[switches(y, x) for y, x in zip(scores["be"], scores["b"])],
        less_forgetting=paired(rescue),
        less_forgetting_per_old=[paired(x) for x in rescue],
        old_immediate_difference=paired(ewc[:2] - vanilla[:2] - rescue),
    )
    old_start_v = vanilla[:2] + old_v
    old_start_e = ewc[:2] + old_e
    strata = {}
    for name, selector in [
        ("correct_in_both", (old_start_e == 1) & (old_start_v == 1)),
        ("incorrect_in_both", (old_start_e == 0) & (old_start_v == 0)),
        ("different_at_acquisition", old_start_e != old_start_v),
    ]:

        def partition(z):
            return int(z[:2][selector].sum())

        strata[name] = dict(
            n=int(selector.sum()), ordinary=partition(vanilla), ewc=partition(ewc)
        )
    assert sum(x["n"] for x in strata.values()) == 640
    assert (
        sum(x["ewc"] - x["ordinary"] for x in strata.values())
        == result["comparison"]["terminal_old"]["net"]
    )
    result["old_outcome_diagnostic"] = strata
    for name, x, y in [
        ("all", "ce", "c"),
        ("vanilla_vs_frozen", "c", "s0"),
        ("ewc_vs_frozen", "ce", "s0"),
    ]:
        iv, iu = [np.asarray([t["invalid"] for t in raw[k]], dtype=bool) for k in (x, y)]
        d = scores[x] - scores[y]
        both_valid = ~(iv | iu)
        result.setdefault("format_diagnostic", {})[name] = dict(
            n_both_valid=int(both_valid.sum()),
            net_both_valid=int(d[both_valid].sum()),
            net_other=int(d[~both_valid].sum()),
            other_n=int((~both_valid).sum()),
        )
    for stage, group in [("a", "g1"), ("b", "g2"), ("be", "g2"), ("c", "g3"), ("ce", "g3e")]:
        fitted = train["fit_" + stage]
        assert fitted["examples"] == train[group]["accepted"]
        assert fitted["steps"] == math.ceil(fitted["examples"] / 16) == len(fitted["ce"])
        assert len(fitted["norm"]) == len(fitted["penalty"]) == len(fitted["ce"])
        assert (max(fitted["penalty"]) > 0) == (stage in ["be", "ce"])
        assert fitted["move_l2"] > 0
        assert np.isfinite(
            [fitted[k] for k in ("norm", "penalty", "ce", "penalty_grad_rel")]
        ).all()
    for stage in (1, 2):
        f = train["fisher" + str(stage)]
        assert f["n"] == 100 and f["current_sum"] > 0
        prev = 0 if stage == 1 else train["fisher1"]["F_sum"]
        assert math.isclose(f["F_sum"], 0.9 * prev + f["current_sum"], rel_tol=1e-5)
    assert train["fit_b"]["examples"] == train["fit_be"]["examples"]
    assert math.isclose(train["fit_b"]["ce"][0], train["fit_be"]["ce"][0], abs_tol=2.0e-5)
    result["bootstrap"] = dict(replicates=N_BOOT, seed=292171)
    (DEST / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key, pt in result["points"].items():
        print(key, pt["correct"], round(pt["macro"], 3))
    for key in ("ordinary", "ewc"):
        print(key, "forgetting", result["branches"][key]["forgetting"])
    for key in ("terminal", "less_forgetting"):
        print(key, result["comparison"][key])


if __name__ == "__main__":
    main()
