"""Prospective paired retrieval test using a frozen action bank."""
import importlib.util
import json
from pathlib import Path
import random
import time

HERE = Path(__file__).resolve().parent
previous = HERE.parent / ("phase17" if (HERE.parent / "phase17").exists() else "trial17")
spec = importlib.util.spec_from_file_location("delivery", previous / "experiment.py")
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)
base = delivery.base
chooser = delivery.six.chooser


def candidate_bank(domain, sequence):
    bank = []
    for stage in range(1, 5):
        update = chooser.updates[domain, sequence, stage]
        if update["diag"]["valid"]:
            bank.insert(0, dict(examples=chooser.examples[domain][update["task"]][:4],
                                rule=update["proposal"]["parsed"]))
    return bank


def with_actions(bank):
    result = []
    for candidate in bank:
        op, status, sign = candidate["rule"]["action"]
        description = f"Executable behavior: operation={op}, status={status}, sign={sign}."
        result.append(dict(candidate, examples=[*candidate["examples"], description]))
    return result


def run_pair(domain, sequence, task, request, bank, cache):
    packet = base.cases(domain, sequence + 1800, task, "fresh18", 1)[0]
    packet["request"] = request
    arms = [("examples", bank), ("described", with_actions(bank))]
    random.Random(f"18/{domain}/{sequence}/{task}").shuffle(arms)
    for arm, candidates in arms:
        folder = base.ROOT / domain / str(sequence) / f"{task}-{arm}"
        output = folder / "outcome.json"
        if output.exists():
            continue
        index, valid = chooser.select(request, candidates, cache)
        state = base.empty(domain)
        if index:
            state["default"] = bank[index - 1]["rule"]["action"]
        start = time.monotonic()
        result = delivery.session.execute(folder, state, packet, prepare=delivery.combine, finish=delivery.finish)
        installed = "Total: " + base.answer(state, packet)
        receipts, _ = delivery.six.audit(folder / "events.jsonl", installed)
        result.update(domain=domain, sequence=sequence, task=task, arm=arm, selected=index,
                      action=state["default"], valid_choice=valid, installed=installed, receipts=receipts,
                      expected="Total: " + base.objective(domain, task, packet), seconds=time.monotonic()-start)
        base.save(output, result)


def main():
    calls = base.ROOT / "calls.jsonl"
    cache = {r["prompt"]: r["reply"] for r in map(json.loads, calls.read_text().splitlines())} if calls.exists() else {}
    queries = json.loads((HERE / "queries.json").read_text())
    for sequence in range(80, 88):
        for domain, requests in queries.items():
            bank = candidate_bank(domain, sequence)
            for task in base.ORDERS[sequence % 4]:
                run_pair(domain, sequence, task, requests[task], bank, cache)
            print("completed", domain, sequence, flush=True)
        if sequence == 80:
            rows = [base.get(p) for p in base.ROOT.glob("*/80/*/outcome.json")]
            if len(rows) != 24 or not any(r["receipts"] for r in rows):
                raise RuntimeError("Initial pairs incomplete or lack direct receipts")
    base.save(base.ROOT / "complete.json", dict(pairs=96, sessions=192))


if __name__ == "__main__":
    main()
