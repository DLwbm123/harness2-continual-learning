"""Public, task-level aggregates only. Private inputs stay in archived job directories."""

from pathlib import Path
from collections import Counter
import sys, json


def load(d):
    return json.loads(d.read_text())


def save(path, record):
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def summary(root, target):
    target.mkdir(exist_ok=True)
    measures = {}
    initial = load(root / "265/complete.json")["marks"]["plain"]
    for n in (265, 266, 267):
        run = root / str(n)
        c = load(run / "complete.json")
        for method, marks in c["marks"].items():
            traces = [
                json.loads(row) for row in (run / (method + ".jsonl")).read_text().splitlines()
            ]
            assert len(marks) == len(traces) == 46
            assert all(len(item["rows"]) == r["steps"] for r, item in zip(marks, traces))
            assert [(row["task"], row["v"]) for row in traces] == [
                (q["task"], q["v"])
                for q in map(json.loads, (root / "265/plain.jsonl").read_text().splitlines())
            ]
            succ = sum(row["success"] for row in marks)
            measures[str(n) + "_" + method] = dict(
                n=len(marks),
                completed=succ,
                pct=round(100 * succ / len(marks), 4),
                negative=sum(q["end"] < 0 for q in marks),
                first_negative=sum(q["end"] < 0 and q["steps"] == 1 for q in marks),
                mean_raw=round(sum(q["end"] for q in marks) / len(marks), 4),
                mean_clipped=round(sum(max(0, q["end"]) for q in marks) / len(marks), 4),
                steps=sum(q["steps"] for q in marks),
                changed_state=sum(t["changed"] for a in traces for t in a["rows"]),
                gain_vs_direct=sum(
                    int(not s["success"] and t["success"]) for s, t in zip(initial, marks)
                ),
                loss_vs_direct=sum(
                    int(s["success"] and not t["success"]) for s, t in zip(initial, marks)
                ),
            )
    measures["268"] = dict(
        sum((Counter(a) for a in load(root / "268/complete.json")["blocks"].values()), Counter())
    )
    for n in (269, 270):
        d = root / str(n)
        info = load(d / "complete.json")
        measures[str(n)] = dict(
            totals=sum((Counter(r) for r in info["diagnostics"].values()), Counter()),
            injection_check=info["check"],
            matched=load(d / "contrast.json"),
            stream=load(d / "diagnostic.json"),
        )
    save(target / "training.json", measures)
    runs = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not d.name.isdigit() or not (d / "exit1").exists():
            continue
        info = load(d / "budget.json")
        checks = list(map(json.loads, (d / "storage.jsonl").read_text().splitlines()))
        run = load(d / "complete.json") if (d / "complete.json").exists() else {}
        end = next(
            line.split()
            for line in (d / "run1.log").read_text().splitlines()
            if line.startswith("finished ") and len(line.split()) == 4
        )
        assert float(end[1]) <= info["deadline"] and int(end[2]) == int((d / "exit1").read_text())
        peak = max([q["used"] for q in checks] + [int(end[3])]) - info["series_baseline"]
        runs[d.name] = dict(
            exit=int(end[2]),
            elapsed_s=round(float(end[1]) - info["start"], 2),
            series_peak_bytes=peak,
            monitor_samples=len(checks),
            usage=run.get("stats", {}),
        )
        if "patch" in run:
            runs[d.name]["policy_readout"] = run["patch"]
        if "training" in run:
            runs[d.name]["final_train"] = [v[-1] for v in run["training"].values()]
        if "fits" in run:
            save(target / "attention_fit.json", run)
        if int(d.name) >= 274 and "duplicates" in run:
            save(target / f"consensus{d.name}.json", run)
    save(target / "resources.json", runs)


if __name__ == "__main__":
    summary(Path(sys.argv[1]), Path(sys.argv[2]))
