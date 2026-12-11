"""Acquire new procedures from a sequential stream and evaluate their reuse."""
from decimal import Decimal, ROUND_HALF_UP
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
prior = HERE.parent/("phase23" if (HERE.parent/"phase23").is_dir() else "trial23")
spec = importlib.util.spec_from_file_location("binding",prior/"experiment.py")
binding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binding)
deployment = binding.deployment
acquisition, base = deployment.acquisition, deployment.base
make_packet = deployment.retention.make_packet


def score(action, column, rows):
    operation, status, sign = action
    values = [Decimal(r[column]) for r in rows if r["status"] == status or status == "*"]
    if sign == "positive":
        values = [v for v in values if v > 0]
    if sign == "negative":
        values = [v for v in values if v < 0]
    if operation == "count":
        result = Decimal(len(values))
    elif operation == "mean":
        result = sum(values, Decimal(0))/len(values) if values else Decimal(0)
    elif operation == "max":
        result = max(values,default=Decimal(0))
    elif operation == "abs_sum":
        result = sum(map(abs,values),Decimal(0))
    elif operation == "sum":
        result = sum(values,Decimal(0))
    else:
        raise ValueError(operation)
    return format(result.quantize(Decimal(".01"),rounding=ROUND_HALF_UP),".2f")


def stream(domain, seq, tasks, cache):
    banks = {"joint":[], "verified":[]}
    order = base.ORDERS[seq%4]
    for stage, task in enumerate(order,1):
        folder = base.ROOT/"learning"/domain/str(seq)/str(stage)
        examples = tasks[task]["learn"]
        packets = [make_packet(domain, seq, task, phrase, f"24-train-{i}") for i,phrase in enumerate(examples)]
        prompt = (base.schema(domain)+"Propose one rule implementing these related requests. "
                  "Generalize to unseen phrasing without matching unrelated requests. Examples: "+json.dumps(packets))
        seed = 24000 + 1000*list(base.DOMAINS).index(domain) + 10*seq + stage
        proposal = base.ask(folder/"proposal.json",prompt,seed)
        original = proposal["action"] if base.valid(proposal,domain) else None
        votes = folder/"votes.json"
        if not votes.exists():
            base.save(votes,acquisition.acquire(domain,examples))
        checked = base.get(votes)["action"] or original
        for arm,action in (("joint",original),("verified",checked)):
            if action is not None:
                banks[arm].insert(0,dict(examples=examples,rule=dict(action=action)))
        base.save(folder/"installed.json",dict(task=task,joint=original,verified=checked))
    def evaluate(domain, task, packet):
        action = tasks[task]["action"]
        return action, score(action,base.DOMAINS[domain][0],packet["rows"])
    for task in order:
        packet = make_packet(domain,seq,task,tasks[task]["test"],"24-test")
        acquisition.measure_pair(domain,seq,task,packet,banks,cache,base.ROOT,
                                 f"24/{domain}/{seq}/{task}",preparations=dict.fromkeys(banks,binding.bind_request),
                                 evaluator=evaluate)
    print("completed",domain,seq,flush=True)


def main():
    tasks = json.loads((HERE/"tasks.json").read_text())
    calls = base.ROOT/"calls.jsonl"
    cache = {r["prompt"]:r["reply"] for r in map(json.loads,calls.read_text().splitlines())} if calls.exists() else {}
    for seq in range(80,88):
        for domain, group in tasks.items():
            stream(domain,seq,group,cache)
        if seq == 80:
            first = [base.get(p) for p in base.ROOT.glob("*/80/*/outcome.json")]
            if len(first) != 24 or not any(r["receipts"] for r in first):
                raise RuntimeError("Initial pairs incomplete or no direct receipts")
    base.save(base.ROOT/"complete.json",dict(pairs=96,sessions=192,updates=96))


if __name__ == "__main__":
    main()
