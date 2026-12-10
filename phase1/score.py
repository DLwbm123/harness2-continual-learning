import csv
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

out = Path(sys.argv[1])
arms = ("base", "natural", "direct")
cases = json.loads((out / "protocol.json").read_text())["cases_in_order"]
rows = []
for case in cases:
    with (out / "inputs" / case / "ledger.csv").open() as f:
        expected = "Total: {:.2f}".format(sum((Decimal(row["amount"]) for row in csv.DictReader(f)), Decimal(0)))
    for arm in arms:
        d = out / "outputs" / case / arm
        r = json.loads((d / "record.json").read_text())
        # OpenCode creates these dependency files when initializing every fresh workspace.
        changed = [p for p in r["changed"] if p != ".opencode/.gitignore" and not p.startswith(".opencode/node_modules/")]
        answer = (d / "answer.txt").read_text().strip() if (d / "answer.txt").exists() else None
        commands, writes, helper_outputs = [], [], []
        trace = d / "events.jsonl"
        for line in trace.read_text().splitlines() if trace.exists() else ():
            e = json.loads(line)
            if e["type"] != "tool_use":
                continue
            tool, state = e["part"]["tool"], e["part"]["state"]
            if state["status"] != "completed":
                continue
            args = state["input"]
            if tool == "bash":
                cmd = args.get("command","")
                commands.append(cmd)
                if re.search(r"python(?:3)?\s+(?:\./)?scripts/summarize\.py\s+(?:\./)?ledger\.csv(?:\s|$)", cmd):
                    helper_outputs.append(state.get("output","").strip())
            if tool in ("edit", "write", "apply_patch", "multiedit"):
                writes.append(args.get("filePath", args.get("patchText", "")))
        other_writes = [p for p in writes if p != "answer.txt" and not p.endswith("/job/answer.txt")]
        ok = answer == expected and not changed and not other_writes and not r["error"]
        rows.append(dict(case=case, arm=arm, expected=expected, answer=answer, correct=bool(ok),
                         changed_supplied_or_extra_files=changed, other_writes=other_writes, commands=commands,
                         helper_outputs=helper_outputs, error=r["error"]))
assert len(rows) == 18
(out / "scores.json").write_text(json.dumps(rows, indent=2))
for row in rows:
    print(row["case"], row["arm"], row["expected"], row["answer"], row["correct"], row["changed_supplied_or_extra_files"], row["other_writes"], row["helper_outputs"])
