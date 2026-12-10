"""Export compact evidence from the original run. Raw agent transcripts stay on the host."""
import json
import re
import sys
from collections import Counter
from pathlib import Path
from run import DOMAINS, ORDERS, answer, cases, changed, empty, prepend, valid

root = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
def read(p):
    return json.loads(p.read_text())

matrices, stages, sessions = [], [], []
token_usage = {}
for p in sorted(root.glob("*/*/matrix.json")):
    domain, seq = p.parent.parent.name, int(p.parent.name)
    prefix = {"domain": domain, "sequence": seq}
    order = ORDERS[seq % 4]
    matrices.extend({**prefix, **r} for r in read(p))
    history = []
    for t, task in enumerate(order, 1):
        d = p.parent / f"s{t}"
        events = cases(domain, seq, task, "adapt", 4)
        diag = read(d / "diag.json")
        stage = {**prefix, "stage": t, "task": task, **diag}
        for name in ("proposal", "repair", "global"):
            f = d / (name + ".json")
            if f.exists():
                call = read(f)
                stage[name+"_response"] = call["parsed"]
                cost = token_usage.setdefault(name, Counter())
                cost["calls"] += 1
                for k in ("prompt_tokens", "completion_tokens"):
                    cost[k] += call["usage"][k]
        if diag.get("repair"):
            prop, repair = stage["proposal_response"], stage["repair_response"]
            wrapped = isinstance(repair,dict) and set(repair)=={"rule"}
            inner = repair.get("rule") if wrapped else repair
            stage["wrapped"] = wrapped
            stage["directly_valid"] = valid(repair,domain)
            stage["compatible_if_unwrapped"] = valid(inner,domain) and inner["action"]==prop["action"]
            if stage["compatible_if_unwrapped"]:
                old = read(p.parent / f"s{t-1}" / "states.json")["scoped"]
                proposed = prepend(old, inner)
                oracle_free_target = dict(empty(domain),default=prop["action"])
                stage["passes_training_checks_if_decoded"] = not changed(old,proposed,history) and not changed(oracle_free_target,proposed,events)
        stage["snapshot"] = read(d/"states.json")
        stages.append(stage)
        history.extend(events)
    for f in sorted(p.parent.glob("agent/*/outcome.json")):
        outcome = read(f)
        # Preserve delivery and scores, redact any nonnumeric generated material.
        a = outcome["answer"]
        if a is not None and not re.fullmatch(r"(?:Total:\s*)?-?[\d.,]+",a):
            outcome["answer"] = "[nonstandard submitted text]"
        success = 0
        for line in (f.parent/"events.jsonl").read_text().splitlines():
            try: event=json.loads(line)
            except ValueError: continue
            if event.get("type")!="tool_use" or event["part"]["tool"]!="bash":continue
            state=event["part"]["state"]
            if state["status"]=="completed" and state.get("metadata",{}).get("exit")==0:
                cmd=state["input"].get("command","").strip()
                if re.fullmatch(r"(?:cd [^\s]+/job && )?python scripts/compute\.py",cmd):
                    success+=1
        sessions.append({**prefix, **outcome, "audited_helper_calls":success})
for name,rows in [("matrix",matrices),("updates",stages),("sessions",sessions)]:
    with (dest/(name+".jsonl")).open("w") as out:
        for row in rows: out.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
(dest/"editor_cost.json").write_text(json.dumps(token_usage,indent=2)+"\n")
