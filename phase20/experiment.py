"""Evaluate identical unseen packets at two historical library snapshots."""
import importlib.util
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
local = (HERE.parent/"phase19").is_dir()
prior = HERE.parent/("phase19" if local else "trial19")
spec = importlib.util.spec_from_file_location("acquisition", prior/"experiment.py")
acquisition = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acquisition)
base, chooser = acquisition.base, acquisition.chooser


def make_packet(domain, seq, task, request, seed_prefix="20"):
    column, statuses, _ = base.DOMAINS[domain]
    rng = random.Random(f"{seed_prefix}/{domain}/{seq}/{task}")
    rows = []
    for status in statuses:
        values = [rng.randint(1, 999) for _ in range(3)]
        if domain == "ledger":
            values[0] *= -1
            values[2] *= rng.choice([-1, 1])
        rows.extend({"status": status, column: v} for v in [0, *values])
    rng.shuffle(rows)
    return dict(request=request, rows=rows)


def stream(domain, seq, queries, verified, cache):
    snapshots = []
    tasks = []
    banks = {"original": [], "verified": []}
    for stage in range(1, 5):
        key = (domain, seq, stage)
        update = chooser.updates[key]
        task = update["task"]
        tasks.append(task)
        original = update["proposal"]["parsed"]["action"] if update["diag"]["valid"] else None
        for arm, action in (("original", original), ("verified", verified[key] or original)):
            if action:
                banks[arm].insert(0, dict(examples=chooser.examples[domain][task][:4], rule=dict(action=action)))
        snapshots.append({arm: entries.copy() for arm, entries in banks.items()})
    for index, task in enumerate(tasks[:3]):
        packet = make_packet(domain, seq, task, queries[task])
        for when, library in (("immediate", snapshots[index]), ("delayed", snapshots[-1])):
            acquisition.measure_pair(domain, seq, task, packet, library, cache, base.ROOT/when,
                                     f"20/{domain}/{seq}/{task}/{when}")
    print("completed", domain, seq, flush=True)


def main():
    entries = prior/("recorded" if local else "export")/"updates.jsonl"
    verified = {(r["domain"], r["sequence"], r["stage"]):r["action"]
                for r in map(json.loads, entries.read_text().splitlines())}
    assert len(verified) == 96
    calls = base.ROOT/"calls.jsonl"
    cache = {r["prompt"]: r["reply"] for r in map(json.loads, calls.read_text().splitlines())} if calls.exists() else {}
    queries = json.loads((HERE/"queries.json").read_text())
    for seq in range(80, 88):
        for domain, requests in queries.items():
            stream(domain, seq, requests, verified, cache)
        if seq == 80:
            first = [base.get(p) for p in base.ROOT.glob("*/*/80/*/outcome.json")]
            if len(first) != 36 or not any(r["receipts"] for r in first):
                raise RuntimeError("Initial block incomplete or no direct receipts")
    base.save(base.ROOT/"complete.json", dict(units=72, sessions=288))


if __name__ == "__main__":
    main()
