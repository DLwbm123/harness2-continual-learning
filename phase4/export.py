"""Export replayable synthetic records and descriptive diagnostics from completed streams."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from analyze import changes, correct, fires
from experiment import BANK, SEQUENCES, base, examples

def main():
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    costs = defaultdict(Counter)
    c = Counter({"beneficial_conflicting_candidates":0, "rescued":0})
    per = defaultdict(Counter)
    with (output / "updates.jsonl").open("w") as updates, (output / "matrix.jsonl").open("w") as matrices:
        for domain in BANK:
            for seq in SEQUENCES:
                folder = base.ROOT / domain / str(seq)
                old = base.empty(domain)
                prior = []
                for stage, task in enumerate(base.ORDERS[seq % 4], 1):
                    sub = folder / f"s{stage}"
                    states = base.get(sub / "states.json")
                    diag = base.get(sub / "diag.json")
                    row = dict(domain=domain, sequence=seq, stage=stage, task=task, diag=diag, states=states)
                    for kind in ("proposal","repair","global"):
                        if not (sub / (kind + ".json")).exists():
                            continue
                        r = base.get(sub / (kind + ".json"))
                        row[kind] = {"parsed":r["parsed"], "usage":r["usage"]}
                        costs[kind]["calls"] += 1
                        for key in ("prompt_tokens","completion_tokens"):
                            costs[kind][key] += r["usage"][key]
                    queries = [(task, e) for e in examples(domain, seq, task, "heldout")]
                    if diag["valid"]:
                        p = row["proposal"]["parsed"]
                        raw = base.prepend(old,p)
                        gain, _ = changes(old,raw,domain,queries)
                        _, loss = changes(old,raw,domain,prior)
                        actual_gain, _ = changes(old,states["scoped"],domain,queries)
                        _, actual_loss = changes(old,states["scoped"],domain,prior)
                        row["local"] = dict(candidate_gains=gain,candidate_old_losses=loss,actual_gains=actual_gain,actual_old_losses=actual_loss)
                        if p["action"]==base.target(domain,task) and gain and loss:
                            c["beneficial_conflicting_candidates"] += 1
                            c["rescued"] += bool(diag["scoped"].get("valid_repair") and diag["scoped"]["accepted"] and actual_gain and not actual_loss)
                        if diag["scoped"].get("valid_repair") and diag["scoped"]["accepted"]:
                            c["accepted_repairs_with_training_old_changes"] += bool(diag["scoped"]["old_changes"])
                            for k,v in row["local"].items():
                                c["accepted_repair_"+k] += v
                    prior.extend(queries)
                    old = states["scoped"]
                    print(json.dumps(row,separators=(",",":")),file=updates)
                rows = base.get(folder / "matrix.json")
                for r in rows:
                    print(json.dumps(dict(domain=domain,sequence=seq,**r),separators=(",",":")),file=matrices)
                    if r["stage"]==4: per[domain][r["arm"]] += r["correct"]
                # Post hoc upper bound for routing among the installed actions, judged on numeric outputs.
                for task,event in prior:
                    rules = states["raw"]["rules"]
                    options = [states["raw"]["default"]] + [r["action"] for r in rules]
                    c["raw_oracle_correct"] += any(correct(dict(old,rules=[],default=a),domain,task,event) for a in options)
                    c["raw_actual_correct"] += correct(states["raw"],domain,task,event)
                    c["queries"] += 1
    result = dict(counters=c, cost=costs, final_correct_by_domain=per)
    (output / "diagnosis.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__ == "__main__":
    main()
