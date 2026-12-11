"""Compare random and disagreement-selected behavioral questions at equal call counts."""
from collections import Counter
from decimal import Decimal
import importlib.util
import itertools
import json
import math
from pathlib import Path
import random
import time

HERE = Path(__file__).resolve().parent
prior = HERE.parent / ("phase24" if (HERE.parent / "phase24").is_dir() else "trial24")
spec = importlib.util.spec_from_file_location("acquisition_stream", prior / "experiment.py")
stream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stream)
base = stream.base
ARMS = ("verified", "random", "adaptive")


def prediction(domain, action, rows):
    program = dict(base.empty(domain), default=action)
    return Decimal(base.answer(program, dict(request="", rows=rows)))


def probe_pool(domain, candidates, rng):
    column, statuses, _ = base.DOMAINS[domain]
    probes = []
    values = [-7, -1, 0, 2, 9] if domain == "ledger" else [0, 1, 2, 9]
    for offset in range(3):
        before = [{"status": s, column: values[(i+offset) % len(values)]}
                  for i, s in enumerate(statuses)]
        initial = [prediction(domain, action, before) for action in candidates]
        for s, value in itertools.product(statuses, values):
            added = {"status": s, column: value}
            after = [prediction(domain, action, before+[added]) for action in candidates]
            directions = ["up" if b > a else "down" if b < a else "same" for a,b in zip(initial,after)]
            if len(set(directions)) > 1:
                probes.append((before, added, directions))
    rng.shuffle(probes)
    return probes


def impurity(directions, scores):
    mass = Counter()
    for direction, score in zip(directions, scores):
        mass[direction] += math.exp(score-max(scores))
    total = sum(mass.values())
    return 1-sum((m/total)**2 for m in mass.values())


def learn(domain, seq, stage, examples, task, folder):
    result_path = folder / "decision.json"
    if result_path.exists():
        return base.get(result_path)
    packets = [stream.make_packet(domain,seq,task,phrase,f"25-train-{i}") for i,phrase in enumerate(examples)]
    prompt = (base.schema(domain)+"Propose one rule implementing these related requests. "
              "Generalize to unseen phrasing without matching unrelated requests. Examples: "+json.dumps(packets))
    seed = 25000 + list(base.DOMAINS).index(domain)*1000 + seq*10 + stage
    proposal = base.ask(folder/"proposal.json", prompt, seed)
    original = proposal["action"] if base.valid(proposal, domain) else None
    if not (folder/"votes.json").exists():
        base.save(folder/"votes.json", stream.acquisition.acquire(domain, examples))
    verification = base.get(folder/"votes.json")
    incumbent = verification["action"] or original
    support = [Counter(x for x in votes + ([original[i]] if original else []) if x is not None)
               for i,votes in enumerate(verification["votes"])]
    actions = sorted(itertools.product(*support))
    prior_scores = [sum(support[i][v] for i,v in enumerate(action)) for action in actions]
    pool = probe_pool(domain, actions, random.Random(seed))
    record = dict(task=task, candidates=actions, choices={"verified":incumbent}, probes={})
    for arm in ("random", "adaptive"):
        scores = prior_scores.copy()
        remaining = list(range(len(pool)))
        used = []
        for _ in range(min(3,len(pool))):
            idx = remaining[0] if arm=="random" else max(remaining,key=lambda j:impurity(pool[j][2],scores))
            remaining.remove(idx)
            before, added, directions = pool[idx]
            path = folder/f"question-{idx}.json"
            if not path.exists():
                question = ("All requests describe the same calculation. Adding exactly the indicated row "
                            "to the table, does the requested numerical result go up, stay the same, or go down? "
                            "Compare signed values. Choose one option.\n"+json.dumps(
                                dict(requests=examples, table=before, added_row=added,
                                     options=dict(A="up", B="same", C="down"))))
                start = time.monotonic()
                response = stream.acquisition.call(question,list("ABC"),True)
                reply = response["choices"][0]["message"]["content"].strip()
                direction = {"A":"up","B":"same","C":"down"}[reply]
                base.save(path,dict(direction=direction,usage=response["usage"],seconds=time.monotonic()-start))
            result = base.get(path)
            scores = [s + 2*(d == result["direction"]) for s,d in zip(scores,directions)]
            used.append(idx)
        chosen = incumbent
        if used:
            best = max(range(len(actions)),key=lambda j:(scores[j],list(actions[j])==incumbent))
            chosen = list(actions[best])
        record["choices"][arm] = chosen
        record["probes"][arm] = used
    assert len(record["probes"]["random"]) == len(record["probes"]["adaptive"])
    base.save(result_path,record)
    return record


def run_sequence(domain, seq, tasks, cache):
    root = base.ROOT/domain/str(seq)
    if (root/"scores.json").exists():
        return
    snapshots = []
    banks = {a:[] for a in ARMS}
    order = base.ORDERS[seq%4]
    for stage, task in enumerate(order,1):
        examples = tasks[task]["learn"]
        update = learn(domain,seq,stage,examples,task,root/str(stage))
        for arm,action in update["choices"].items():
            if action:
                banks[arm].insert(0,dict(examples=examples,rule=dict(action=action)))
        snapshots.append({a:entries.copy() for a,entries in banks.items()})
    rows = []
    for i,task in enumerate(order):
        packet = stream.make_packet(domain,seq,task,tasks[task]["test"],"25-test")
        expected = stream.score(tasks[task]["action"],base.DOMAINS[domain][0],packet["rows"])
        for moment,bank in ([("immediate",snapshots[i])] if i<3 else []) + [("final",snapshots[-1])]:
            for arm, entries in bank.items():
                choice, valid = stream.acquisition.chooser.select(packet["request"],entries,cache)
                action = entries[choice-1]["rule"]["action"] if choice else base.empty(domain)["default"]
                actual = prediction(domain,action,packet["rows"])
                rows.append(dict(domain=domain,sequence=seq,stage=i+1,task=task,arm=arm,moment=moment,
                                 correct=actual==Decimal(expected),exact_selected=action==tasks[task]["action"],
                                 selected=choice,valid=valid))
    assert len(rows)==21 and len({(r["stage"],r["arm"],r["moment"]) for r in rows})==21
    base.save(root/"scores.json",rows)
    print("completed",domain,seq,flush=True)


if __name__ == "__main__":
    groups = base.get(HERE/"tasks.json")
    calls = base.ROOT/"calls.jsonl"
    cache = {r["prompt"]:r["reply"] for r in map(json.loads,calls.read_text().splitlines())} if calls.exists() else {}
    for sequence in range(80,88):
        for domain, tasks in groups.items():
            run_sequence(domain,sequence,tasks,cache)
    base.save(base.ROOT/"complete.json",dict(streams=24,updates=96,paired_final_requests=96))
