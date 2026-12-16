"""Descriptive checks for topic concentration and within-episode success transitions."""

from pathlib import Path
import json, sys
import numpy as np


def topics(panel, lookup):
    records = panel["by_task"]
    assert set(records) == set(lookup)
    families = sorted(set(lookup.values()))
    names = "F J B N C V X Z H P".split()

    def rates(tasks):
        return {
            a: float(
                100 * np.mean([np.mean(records[k]["correct"][a]) / records[k]["n"] for k in tasks])
            )
            for a in names
        }

    def rounded(r):
        return {k: round(v, 5) for k, v in r.items()}

    members = {f: [k for k in lookup if lookup[k] == f] for f in families}
    per_topic = {f: rates(g) for f, g in members.items()}
    out = {}
    for pair in "C-F V-F V-C X-F X-Z".split():
        a, b = pair.split("-")
        values = {f: x[a] - x[b] for f, x in per_topic.items()}
        rest = {f: rates([k for k in lookup if lookup[k] != f]) for f in families}
        leave = {f: x[a] - x[b] for f, x in rest.items()}
        out[pair] = dict(
            per_topic=rounded(values),
            without_topic=rounded(leave),
            mean_across_topics=round(float(np.mean(list(values.values()))), 5),
        )
    return dict(
        coverage={
            f: dict(types=len(g), cases=sum(records[k]["n"] for k in g)) for f, g in members.items()
        },
        rates={f: rounded(r) for f, r in per_topic.items()},
        pairs=out,
    )


def flips(terminal, curve):
    """Only score inputs from the same task, position, order and variation together."""
    assert terminal["orders"] == curve["orders"]
    order = terminal["orders"]
    result = {}
    for name in ["C", "V"]:
        rows = []
        for k, before in curve["data"].items():
            end = terminal["data"][k]
            for o, seq in enumerate(order):

                def outcomes(key):
                    return np.array([i["ok"] for i in key], dtype=int)

                arm = [before[name + str(t) + str(o)] for t in range(3)]
                arm += [end[name if name == "C" else name + str(o)], end["F"]]
                assert all([x["i"] for x in v] == [x["i"] for x in arm[0]] for v in arm)
                rows.append(
                    np.stack([*map(outcomes, arm), np.full(len(arm[0]), int(k != seq[-1]))])
                )
        pre, mid, post, final, frozen, prior = np.concatenate(rows, axis=1)
        assert len(pre) == 728

        def change(a, b):
            return dict(
                n=len(a),
                before=int(a.sum()),
                after=int(b.sum()),
                lost=int((a > b).sum()),
                gained=int((b > a).sum()),
                preserved=int((a * b).sum()),
            )

        result[name] = dict(
            base_to_start=change(frozen, pre),
            first=change(pre, mid),
            second=change(mid, post),
            both=change(pre, post),
            old=change(post[prior == 1], final[prior == 1]),
            last=change(post[prior == 0], final[prior == 0]),
        )
    # Restrict both arms to the same old task / order / variation.
    pairs = {}
    contrasts = []
    for k in sorted(curve["data"]):
        old = curve["data"][k]
        end = terminal["data"][k]
        task = []
        for j, seq in enumerate(order):
            if k == seq[-1]:
                continue
            pos = str(j)
            values = []
            for pack in zip(
                old["C2" + pos], old["V2" + pos], end["C"], end["V" + pos], strict=True
            ):
                assert len({s["i"] for s in pack}) == 1
                c, v, cc, vv = [s["ok"] for s in pack]
                case = pairs.setdefault(f"{c}{v}", dict(n=0, c_only=0, v_only=0, both=0, neither=0))
                case["n"] += 1
                case[
                    {(1, 0): "c_only", (0, 1): "v_only", (1, 1): "both", (0, 0): "neither"}[cc, vv]
                ] += 1
                values.append((v - vv) - (c - cc))
            task.append(np.mean(values))
        contrasts.append((sum(task), len(task)))
    num, den = np.asarray(contrasts).T
    idx = np.random.default_rng(262).integers(len(den), size=(10000, len(den)))
    dist = 100 * num[idx].sum(1) / den[idx].sum(1)
    result["old_joint"] = pairs
    result["drop_v_minus_c"] = [
        round(float(b), 5) for b in (100 * num.sum() / den.sum(), *np.percentile(dist, [2.5, 97.5]))
    ]
    assert sum(r["n"] for r in pairs.values()) == result["V"]["old"]["n"]
    return result


if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "recorded"
    get = lambda file: json.loads(file.read_text())
    result = topics(get(base / "panel.json"), get(base / "topics_map.json"))
    if len(sys.argv) > 1:
        assert len(sys.argv) == 3
        result["changes"] = flips(*[get(Path(f)) for f in sys.argv[1:]])
    (base / "scope.json").write_text(json.dumps(result, indent=2) + "\n")
