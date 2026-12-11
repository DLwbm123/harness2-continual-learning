"""Rebuild historical banks in temporal order and test their final deployment."""
import importlib.util
import json
from pathlib import Path
import random
import time

HERE = Path(__file__).resolve().parent
local = (HERE.parent / "phase18").is_dir()


def load(number):
    directory = f"phase{number}" if local else f"trial{number:02}"
    spec = importlib.util.spec_from_file_location(f"stage{number}", HERE.parent / directory / "experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


previous = load(18)
call = load(9).call
base, chooser, delivery = previous.base, previous.chooser, previous.delivery


def acquire(domain, examples):
    fields = {
        "reduction (abs_sum adds magnitudes)": ["sum", "abs_sum", "count", "mean", "max"],
        "row status (* includes all statuses)": ["*", *base.DOMAINS[domain][1]],
        "numeric sign (any includes both directions)": ["any", "positive", "negative"],
    }
    confirmations = []
    costs = []
    for field, options in fields.items():
        votes = []
        for order in (options, options[1:] + options[:1]):
            symbols = list("ABCDE"[:len(order)])
            meanings = dict(zip(symbols, order))
            prompt = ("The requests describe the same operation. Select the " + field +
                      " that implements them. Return one option symbol.\n" +
                      json.dumps(dict(requests=examples, options=meanings)))
            record = call(prompt, symbols, True)
            votes.append(meanings.get(record["choices"][0]["message"]["content"].strip()))
            costs.append(record["usage"])
        confirmations.append(votes)
    verified = all(a is not None and a == b for a, b in confirmations)
    action = [a for a, _ in confirmations] if verified else None
    return dict(votes=confirmations, action=action, usage=costs)


def banks_for(domain, seq):
    banks = {"original": [], "verified": []}
    for stage in range(1, 5):
        update = chooser.updates[domain, seq, stage]
        examples = chooser.examples[domain][update["task"]][:4]
        path = base.ROOT / "updates" / domain / str(seq) / f"{stage}.json"
        if not path.exists():
            base.save(path, acquire(domain, examples))
        action = base.get(path)["action"]
        original = update["proposal"]["parsed"]["action"] if update["diag"]["valid"] else None
        for arm, selected in (("original", original), ("verified", action or original)):
            if selected is not None:
                banks[arm].insert(0, dict(examples=examples, rule=dict(action=selected)))
    return banks


def run_pair(domain, seq, task, request, banks, cache):
    packet = base.cases(domain, seq + 1900, task, "fresh19", 1)[0]
    packet["request"] = request
    measure_pair(domain, seq, task, packet, banks, cache, base.ROOT, f"19/{domain}/{seq}/{task}")


def measure_pair(domain, seq, task, packet, banks, cache, root, order_seed, *, preparations=None, evaluator=None):
    arms = list(banks)
    random.Random(order_seed).shuffle(arms)
    for arm in arms:
        folder = root / domain / str(seq) / f"{task}-{arm}"
        output = folder / "outcome.json"
        if output.exists():
            continue
        bank = banks[arm]
        index, valid = chooser.select(packet["request"], bank, cache)
        state = base.empty(domain)
        if index:
            state["default"] = bank[index-1]["rule"]["action"]
        start = time.monotonic()
        prepare = delivery.combine if preparations is None else preparations[arm]
        result = delivery.session.execute(folder, state, packet, prepare=prepare, finish=delivery.finish)
        installed = "Total: " + base.answer(state, packet)
        receipts, _ = delivery.six.audit(folder/"events.jsonl", installed)
        available = [base.empty(domain)["default"], *[entry["rule"]["action"] for entry in bank]]
        if evaluator is None:
            target, expected = base.target(domain, task), base.objective(domain, task, packet)
        else:
            target, expected = evaluator(domain, task, packet)
        result.update(domain=domain, sequence=seq, task=task, arm=arm, selected=index, action=state["default"],
                      valid_choice=valid, installed=installed, receipts=receipts,
                      target_available=target in available, bank_size=len(bank),
                      expected="Total: "+expected, seconds=time.monotonic()-start)
        base.save(output, result)


def main():
    queries = json.loads((HERE/"queries.json").read_text())
    calls = base.ROOT / "calls.jsonl"
    cache = {r["prompt"]:r["reply"] for r in map(json.loads, calls.read_text().splitlines())} if calls.exists() else {}
    for seq in range(80, 88):
        for domain, requests in queries.items():
            banks = banks_for(domain, seq)
            for task in base.ORDERS[seq%4]:
                run_pair(domain, seq, task, requests[task], banks, cache)
            print("completed", domain, seq, flush=True)
        if seq == 80:
            first = [base.get(p) for p in base.ROOT.glob("*/80/*/outcome.json")]
            if len(first) != 24 or not any(r["receipts"] for r in first):
                raise RuntimeError("Initial pairs incomplete or lack direct receipts")
    base.save(base.ROOT/"complete.json", dict(pairs=96, sessions=192))


if __name__ == "__main__":
    main()
