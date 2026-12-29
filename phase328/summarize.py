"""Aggregate anonymous paired outcomes. The policy never reads these outputs."""
import json
from pathlib import Path

OUT = Path("output")
ARMS = "RKM"
FAMILIES = "ABCDE"


def flatten(panel, subset):
    return [v for f in subset for v in panel[f]]


def accuracy(bits):
    return dict(correct=sum(bits), n=len(bits), rate=sum(bits) / len(bits))


def change(before, after):
    """Same positions in each panel correspond to the same held-out problems."""
    if not before or len(before) != len(after):
        raise ValueError("unpaired panel")
    gain = sum(a < b for a, b in zip(before, after))
    loss = sum(a > b for a, b in zip(before, after))
    return dict(before=accuracy(before), after=accuracy(after), wrong_to_right=gain,
                right_to_wrong=loss, delta_pp=100 * (gain - loss) / len(before))


def summarize(scores, paths):
    def get(tag, f):
        row = scores[tag][f]
        if len(row) != 4 or not all(type(v) is int and v in (0, 1) for v in row):
            raise ValueError("incomplete or invalid score panel")
        return row

    if any(len(paths[a]) != 4 for a in ARMS) or len({paths[a][0] for a in ARMS}) != 1:
        raise ValueError("expected four stages with one shared starting update")
    base = {f: get(paths.get("base", "base"), f) for f in FAMILIES}
    final, learned, arms = {}, {}, {}
    for arm in ARMS:
        end = final[arm] = {f: get(paths[arm][-1], f) for f in FAMILIES}
        first = learned[arm] = {f: get(paths[arm][i], f) for i, f in enumerate("ABCD")}
        retention = {}
        for group in ("A", "B", "C", "ABC"):
            obs = change(flatten(first, group), flatten(end, group))
            obs["forgetting_pp"] = -obs["delta_pp"]
            retention[group] = obs
        arms[arm] = dict(
            final={g: accuracy(flatten(end, g)) for g in (*FAMILIES, "ABC", "ABCD")},
            acquisition={g: change(flatten(base, g), flatten(first, g)) for g in ("A", "B", "C", "D", "ABCD")},
            retention=retention,
            from_base={g: change(flatten(base, g), flatten(end, g)) for g in (*FAMILIES, "ABC", "ABCD")},
        )
    paired = {}
    for arm in "RK":
        comp = {g: change(flatten(final[arm], g), flatten(final["M"], g))
                for g in (*FAMILIES, "ABC", "ABCD")}
        # Positive means less forgetting under M. At acquisition, each arm uses
        # its own actual ancestor, including the teaching branch if selected.
        comp["forgetting_reduction_pp"] = (
            arms[arm]["retention"]["ABC"]["forgetting_pp"] -
            arms["M"]["retention"]["ABC"]["forgetting_pp"])
        comp["same_final_checkpoint"] = paths[arm][-1] == paths["M"][-1]
        paired["M_vs_" + arm] = comp
    positive = all(row["ABCD"]["delta_pp"] > 0 and row["forgetting_reduction_pp"] > 0
                   for row in paired.values())
    return dict(
        units="Rates in [0,1]. Changes and forgetting in percentage points.",
        counts=dict(test=20, per_family=4, old=12, learned=16, unseen=4),
        base={g: accuracy(flatten(base, g)) for g in (*FAMILIES, "ABC", "ABCD")},
        branches=arms, paired=paired, both_positive_point_estimates=positive,
        M_online_B=dict(at_B=accuracy(learned["R"]["B"]),
                        used_teaching_path=paths["M"][1] != paths["R"][1],
                        to_final=change(learned["R"]["B"], final["M"]["B"])),
        anonymous=dict(base=base, after_learning=learned, final=final),
    )


def main():
    scores = json.loads((OUT / "score.json").read_text())
    paths = json.loads((OUT / "paths.json").read_text())
    report = summarize(scores, paths)
    tmp = OUT / "metrics.partial"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(OUT / "metrics.json")
    for arm, record in report["branches"].items():
        print(arm, "ABCD", record["final"]["ABCD"]["correct"], "/16",
              "forgetting_pp", record["retention"]["ABC"]["forgetting_pp"])


if __name__ == "__main__":
    main()
