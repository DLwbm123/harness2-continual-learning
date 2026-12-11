"""Paired update interventions on a fresh phrase bank. Usage: python experiment.py OUT."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
previous = HERE.parent / ("phase3" if (HERE.parent / "phase3/run.py").exists() else "trial03")
sys.path.insert(0, str(previous))
import run as base

BANK = json.loads((HERE / "phrases.json").read_text())
ARMS = ("raw", "gate", "scoped", "global")
SEQUENCES = range(80, 88)


def examples(domain, seq, task, split):
    phrases = BANK[domain][task]
    choices = phrases[:4] if split == "adapt" else phrases[4:]
    rows = base.cases(domain, seq, task, split, len(choices))
    for i, item in enumerate(rows):
        item["request"] = choices[(i + seq) % len(choices)]
    return rows


def decode(reply, action, domain):
    if isinstance(reply, dict) and set(reply) == {"rule"}:
        reply = reply["rule"]
    if base.valid(reply, domain) and reply["action"] == action:
        return reply


def gate(old, proposal, events, history):
    trial = base.prepend(old, proposal)
    plain = dict(old, rules=[], default=proposal["action"])
    return base.changed(old, trial, history), base.changed(plain, trial, events)


def update(folder, domain, seq, stage, states, current, history):
    seed = 5000 + seq * 40 + stage * 3 + list(BANK).index(domain) * 800
    intro = base.schema(domain)
    proposal = base.ask(folder / "proposal.json", intro + "Propose one rule implementing these related requests. "
                        "Generalize to unseen phrasing without matching unrelated requests. Examples: "
                        + json.dumps(current), seed)
    after = states.copy()
    diag = {"valid": base.valid(proposal, domain)}
    if not diag["valid"]:
        return after, diag
    after["raw"] = base.prepend(states["raw"], proposal)
    for arm in ("gate", "scoped"):
        old = states[arm]
        conflicts, misses = gate(old, proposal, current, history)
        rule = proposal
        info = {"old_changes": len(conflicts), "current_misses": len(misses)}
        if arm == "scoped" and (conflicts or misses):
            tentative = base.prepend(old, proposal)
            prompt = {"rule": proposal, "current": [e["request"] for e in current],
                      "counterexamples": [{"request": e["request"], "prior": base.answer(old, e),
                                           "after": base.answer(tentative, e)} for e in conflicts],
                      "missed_current": [e["request"] for e in misses]}
            reply = base.ask(folder / "repair.json", intro + "Repair ONLY the scope (when) of the proposed rule. "
                             "Keep its action. Preserve prior behavior on historical counterexamples and apply "
                             "the action on current examples. Return one rule. " + json.dumps(prompt), seed + 1)
            rule = decode(reply, proposal["action"], domain)
            info["valid_repair"] = rule is not None
            if rule is not None:
                conflicts, misses = gate(old, rule, current, history)
        info["accepted"] = rule is not None and not (conflicts or misses)
        if info["accepted"]:
            after[arm] = base.prepend(old, rule)
        diag[arm] = info
    old = states["global"]
    prompt = {"previous": old, "candidate": proposal, "current_examples": current,
              "historical_examples": [dict(e, prior_output=base.answer(old, e)) for e in history]}
    reply = base.ask(folder / "global.json", intro + "Rewrite the complete backward-compatible rule list. "
                     "Keep the existing default. You may retain, change, reorder or delete old rules. Place "
                     "specific rules first. Return JSON with only a rules array (at most 8 rules). "
                     "Use the new candidate and preserve prior behavior when appropriate. " + json.dumps(prompt), seed + 2)
    rules = reply.get("rules") if isinstance(reply, dict) else None
    if isinstance(rules, list) and len(rules) <= 8 and all(base.valid(r, domain) for r in rules):
        after["global"] = dict(old, rules=rules)
    return after, diag


def stream(domain, seq):
    directory = base.ROOT / domain / str(seq)
    order = base.ORDERS[seq % 4]
    states = {a: base.empty(domain) for a in ARMS}
    history = []
    snapshots = [states]
    for stage, task in enumerate(order, 1):
        folder = directory / f"s{stage}"
        current = examples(domain, seq, task, "adapt")
        states, diag = update(folder, domain, seq, stage, states, current, history)
        base.save(folder / "diag.json", diag)
        base.save(folder / "states.json", states)
        history.extend(current)
        snapshots.append(states)
    matrix = []
    for stage, states in enumerate(snapshots):
        for task in order:
            queries = examples(domain, seq, task, "heldout")
            for arm, program in states.items():
                correct = sum(base.answer(program, e) == base.objective(domain, task, e) for e in queries)
                matrix.append(dict(stage=stage, task=task, arm=arm, correct=correct, n=len(queries)))
    base.save(directory / "matrix.json", matrix)


if __name__ == "__main__":
    for seq in SEQUENCES:
        for domain in BANK:
            stream(domain, seq)
            print("matrix", domain, seq, flush=True)
    base.save(base.ROOT / "complete.json", {"streams": 24, "updates": 96})
