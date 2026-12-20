"""Recompute percentages and paired changes from the public numeric records."""
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean


def ratio(a, b):
    return 100*a/b if b else None


def execution(rows, model):
    x = [v[model] for v in rows]
    wins = sum(c == n for c, n, *_ in x)
    stops = Counter(r[2] for r in x)
    clean = [r for r in x if r[2] == "answer" and not r[4]]
    return dict(n=len(x), wins=wins, fsr=ratio(wins, len(x)), amr=100*mean(c/n for c, n, *_ in x),
                stops=dict(stops), tool_failures=sum(r[4] for r in x),
                clean=len(clean), incomplete_despite_clean=sum(r[0] != r[1] for r in clean),
                calls=sum(r[3] for r in x))


def judging(rows, model):
    m = Counter((v[model], v["truth"]) for v in rows)
    tp, fp, tn, fn = (m[i] for i in [(True, True), (True, False), (False, False), (False, True)])
    rec = ratio(tp, tp+fn)
    spec = ratio(tn, tn+fp)
    return dict(n=len(rows), tp=tp, fp=fp, tn=tn, fn=fn, predicted_success=tp+fp,
                accuracy=ratio(tp+tn, len(rows)), precision=ratio(tp, tp+fp), recall=rec,
                f1=ratio(2*tp, 2*tp+fp+fn), specificity=spec,
                balanced=(rec+spec)/2 if rec is not None and spec is not None else None,
                always_failure=ratio(tn+fp, len(rows)))


def paired(rows, task):
    fn = execution if task == "tests" else judging
    def passed(v, key):
        return v[key][0] == v[key][1] if task == "tests" else v[key] == v["truth"]
    m = Counter((passed(v, "old"), passed(v, "new")) for v in rows)
    old, new = fn(rows, "old"), fn(rows, "new")
    keys = ["fsr", "amr"] if task == "tests" else ["accuracy", "precision", "recall", "f1", "balanced"]
    delta = {k: new[k]-old[k] if None not in (new[k], old[k]) else None for k in keys}
    return dict(old=old, new=new, delta_pp=delta, improved=m[False, True], regressed=m[True, False])


def paired_interval(rows, task):
    """Matched family/order resamples, not independent resampling of repeated outcomes."""
    rng = random.Random(304)
    seeds = [11, 23, 37]
    cells = {(k, s): [v for v in rows if (v["family"], v["seed"]) == (k, s)]
             for k in range(9) for s in seeds}
    assert all(cells.values())
    key = "fsr" if task == "tests" else "accuracy"
    values = []
    for _ in range(2000):
        orders = rng.choices(seeds, k=3)
        families = rng.choices(range(9), k=9)
        sample = [r for i in families for s in orders for r in cells[i, s]]
        values.append(paired(sample, task)["delta_pp"][key])
    values.sort()
    return {key + "_pp_95": [values[49], values[1949]]}


def summarize(pairs):
    t, j = pairs["tests"], pairs["judgments"]
    seeds = [11, 23, 37]
    assert len(t) == 135 and len(j) == 792
    assert {(v["seed"], v["family"], v["case"]) for v in t} == {
        (s, f, c) for s in seeds for f in range(9) for c in range(5)}
    assert all(0 <= r[k][0] <= r[k][1] and r[k][1] > 0 for r in t for k in ("old", "new"))
    assert Counter(v["arm"] for v in j) == dict(reasoningbank=396, ace=396)
    assert len({(v["seed"], v["family"], v["arm"], v["position"]) for v in j}) == 792
    assert all(type(v[k]) is bool for v in j for k in ("old", "new", "truth"))
    assert execution(t, "old")["wins"] == 25
    old = judging(j, "old")
    assert [old[k] for k in ("tp", "fp", "tn", "fn")] == [124, 362, 306, 0]
    results = {}
    for task, rows in [("tests", t), ("judgments", j)]:
        results[task] = dict(overall=paired(rows, task), sensitivity=paired_interval(rows, task),
            by_order={s: paired([v for v in rows if v["seed"] == s], task) for s in seeds},
            by_family=[paired([v for v in rows if v["family"] == f], task) for f in range(9)])
    results["tests"]["by_level"] = [
        paired([v for v in t if v["family"]//3 == k], "tests") for k in range(3)]
    results["judgments"]["by_arm"] = {
        arm: paired([v for v in j if v["arm"] == arm], "judgments") for arm in ("reasoningbank", "ace")}
    # Secondary diagnostic: among the original model's false positives, distinguish
    # transcripts with a completed response and no tool errors from all other records.
    false_alarm = [v for v in j if v["old"] and not v["truth"]]
    missed = {}
    for name, flag in [("clean", True), ("other", False)]:
        subset = [v for v in false_alarm if v["clean"] is flag]
        missed[name] = dict(n=len(subset), corrected=sum(not v["new"] for v in subset))
    results["judgments"]["prior_false_positives"] = missed
    return results


if __name__ == "__main__":
    folder = Path(__file__).parent / "recorded"
    report = summarize(json.loads((folder / "pairs.json").read_text()))
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for name, result in report.items():
        print(name, result["overall"], result["sensitivity"])
