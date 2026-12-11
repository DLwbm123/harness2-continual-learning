"""Compare whole-action and field-wise commits with identical routing inputs."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
local = (HERE.parent/"phase20").is_dir()
prior = HERE.parent/("phase20" if local else "trial20")
spec = importlib.util.spec_from_file_location("retention", prior/"experiment.py")
retention = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retention)
base, chooser = retention.base, retention.chooser


def libraries(domain, seq, records):
    banks = {"whole": [], "fields": []}
    for stage in range(1, 5):
        key = (domain, seq, stage)
        update, record = chooser.updates[key], records[key]
        original = update["proposal"]["parsed"]["action"] if update["diag"]["valid"] else None
        whole = record["action"] or original
        if whole is None:
            continue
        fields = whole if original is None else [
            a if a is not None and a == b else old for (a,b), old in zip(record["votes"], original)
        ]
        examples = chooser.examples[domain][update["task"]][:4]
        for arm, action in (("whole", whole), ("fields", fields)):
            banks[arm].insert(0, dict(examples=examples, rule=dict(action=action)))
    return banks


def main():
    updates = HERE.parent/("phase19/recorded" if local else "trial19/export")/"updates.jsonl"
    records = {(r["domain"],r["sequence"],r["stage"]): r for r in map(json.loads, updates.read_text().splitlines())}
    assert len(records) == 96
    queries = json.loads((HERE/"queries.json").read_text())
    calls = base.ROOT/"calls.jsonl"
    cache = {r["prompt"]:r["reply"] for r in map(json.loads,calls.read_text().splitlines())} if calls.exists() else {}
    for seq in range(80,88):
        for domain, requests in queries.items():
            banks = libraries(domain, seq, records)
            for task in base.ORDERS[seq%4]:
                packet = retention.make_packet(domain, seq, task, requests[task], seed_prefix="21")
                retention.acquisition.measure_pair(domain, seq, task, packet, banks, cache, base.ROOT,
                                                   f"21/{domain}/{seq}/{task}")
            print("completed",domain,seq,flush=True)
        if seq == 80:
            rows = [base.get(p) for p in base.ROOT.glob("*/80/*/outcome.json")]
            if len(rows) != 24 or not any(r["receipts"] for r in rows):
                raise RuntimeError("Initial pairs incomplete or no direct receipts")
    base.save(base.ROOT/"complete.json",dict(pairs=96,sessions=192))


if __name__ == "__main__":
    main()
