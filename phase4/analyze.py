"""Analyze completed streams; never called from the online update path."""
import json
import random
import statistics
from collections import Counter, defaultdict
from experiment import ARMS, BANK, SEQUENCES, base, examples

mean = statistics.mean


def correct(program, domain, task, event):
    return base.answer(program, event) == base.objective(domain, task, event)


def fires(rule, event):
    request = " ".join(event["request"].lower().split())
    return any(all(term in request for term in clause) for clause in rule["when"])


def changes(old, new, domain, labeled):
    gains = losses = 0
    for task, event in labeled:
        before = correct(old, domain, task, event)
        after = correct(new, domain, task, event)
        gains += after and not before
        losses += before and not after
    return gains, losses


def audit(folder, domain, seq, counts):
    order = base.ORDERS[seq % 4]
    queries = {j: [(j, e) for e in examples(domain, seq, j, "heldout")] for j in order}
    old = {a: base.empty(domain) for a in ARMS}
    prior = []
    for stage, task in enumerate(order, 1):
        sub = folder / f"s{stage}"
        states = base.get(sub / "states.json")
        diag = base.get(sub / "diag.json")
        counts["updates"] += 1
        if diag["valid"]:
            p = base.get(sub / "proposal.json")["parsed"]
            right = p["action"] == base.target(domain, task)
            counts["valid_candidates"] += 1
            counts["matching_target_action"] += right
            for label, items in (("adapt", examples(domain, seq, task, "adapt")),
                                 ("heldout", [e for _, e in queries[task]]),
                                 ("off_task", [e for j in order if j != task for _, e in queries[j]])):
                counts[label + "_fired"] += sum(fires(p, e) for e in items)
                counts[label + "_requests"] += len(items)
            old_s = old["scoped"]
            trial = base.prepend(old_s, p)
            new_gain, _ = changes(old_s, trial, domain, queries[task])
            _, lost = changes(old_s, trial, domain, prior)
            info = diag["scoped"]
            counts["training_old_changes_trigger"] += bool(info["old_changes"])
            counts["training_current_misses_trigger"] += bool(info["current_misses"])
            counts["repair_attempts"] += "valid_repair" in info
            counts["valid_repairs"] += info.get("valid_repair", False)
            counts["accepted_repairs"] += "valid_repair" in info and info["accepted"]
            if right and new_gain and lost:
                counts["beneficial_conflicting_candidates"] += 1
                final_gain, _ = changes(old_s, states["scoped"], domain, queries[task])
                _, final_loss = changes(old_s, states["scoped"], domain, prior)
                counts["rescued"] += bool(info.get("valid_repair") and info["accepted"] and final_gain and not final_loss)
        for a in ARMS:
            gain, _ = changes(old[a], states[a], domain, queries[task])
            _, loss = changes(old[a], states[a], domain, prior)
            counts[a + "_current_wrong_to_right"] += gain
            counts[a + "_old_right_to_wrong"] += loss
        old = states
        prior.extend(queries[task])
    for a in ARMS:
        counts[a + "_final_default"] += sum(not any(fires(r, e) for r in old[a]["rules"]) for _, e in prior)
    counts["final_requests_per_arm"] += len(prior)


def main():
    metrics = defaultdict(dict)
    counts = Counter()
    for domain in BANK:
        for seq in SEQUENCES:
            folder = base.ROOT / domain / str(seq)
            rows = base.get(folder / "matrix.json")
            order = base.ORDERS[seq % 4]
            for a in ARMS:
                acc = {(r["stage"], r["task"]): r["correct"] / r["n"] for r in rows if r["arm"] == a}
                metrics[domain, seq][a] = dict(final=mean(acc[4,j] for j in order),
                    learn=mean(acc[t,j]-acc[t-1,j] for t,j in enumerate(order,1)),
                    bwt=mean(acc[4,j]-acc[t,j] for t,j in enumerate(order[:3],1)),
                    forget=mean(max(acc[k,j] for k in range(t,5))-acc[4,j] for t,j in enumerate(order[:3],1)))
            audit(folder, domain, seq, counts)
    report = {"streams": len(metrics), "counts": dict(counts), "arms": {}, "paired_final": {}}
    for a in ARMS:
        report["arms"][a] = {k: mean(m[a][k] for m in metrics.values()) for k in ("final","learn","bwt","forget")}
        if a != "scoped":
            groups = [[metrics[d,s]["scoped"]["final"]-metrics[d,s][a]["final"] for s in SEQUENCES] for d in sorted(BANK)]
            rng = random.Random(917)
            boot = sorted(mean(x for g in groups for x in rng.choices(g,k=len(g))) for _ in range(4000))
            report["paired_final"][a] = [mean(mean(g) for g in groups), boot[99], boot[3899]]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
