"""Produce a small public resource statement from local copies of the two guard records."""

from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
src = root / "runs" / "phase292"
dest = root / "phase292" / "recorded"


def read(k):
    return (src / k).read_text()


def records(k):
    return [json.loads(x) for x in read(k).splitlines() if x.strip()]


def main():
    first = int(read("start"))
    deadline = int(read("deadline"))
    runs = [json.loads(read(k + ".json")) for k in ("done0", "done1")]
    ended = max(x["end"] for x in runs)
    budget = json.loads(read("budget.json"))
    assert ended < budget["deadline"] <= deadline <= first + 86400
    assert budget["device"] == "7"
    statuses = [int(read("exit1")), int(read("exit2"))]
    assert statuses == [0, 0]
    volume = records("increment.jsonl")
    stats = records("storage.jsonl")
    added = max(r["bytes"] for r in volume)
    group = max(r["used"] - int(read("baseline")) for r in stats)
    assert max(added, group) < 40_000_000_000
    assert min(r["free"] for r in stats) > 250_000_000_000
    assert max(x["at"] for x in volume) >= ended
    closed = int(read("close_bytes"))
    assert closed < 40_000_000_000
    data = dict(
        after_exit_run_bytes=closed,
        exits=statuses,
        elapsed_s=round(ended - first, 1),
        hard_timeout_s=deadline - first,
        model_process_s=[r["seconds"] for r in runs],
        peak_torch_GB=max(r["peak_GB"] for r in runs),
        max_sampled_run_bytes=added,
        final_sampled_run_bytes=volume[-1]["bytes"],
        max_sampled_project_increment_bytes=group,
        guard_samples=len(volume),
        disk_stop_bytes=40_000_000_000,
        budget_bytes=50_000_000_000,
        gpus=1,
    )
    dest.mkdir(exist_ok=True)
    (dest / "resources.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data)


if __name__ == "__main__":
    main()
