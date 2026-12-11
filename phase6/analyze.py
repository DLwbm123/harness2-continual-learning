"""Aggregate all paired cases, including missing submissions, and export safe numeric records."""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def analyze(root, destination):
    arms = defaultdict(Counter)
    scores = defaultdict(dict)
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(root.glob("*/*/*/outcome.json")):
        r = json.loads(p.read_text())
        a = r["arm"]
        correct = r["correct"]
        adoption = bool(r["receipts"] and r["answer"]==r["installed"])
        measures = dict(sessions=1, program_correct=r["installed"]==r["expected"], helper_success=bool(r["receipts"]),
                        answer_matches_observed_output=adoption, delivered=r["answer"] is not None,
                        missing=r["answer"] is None, correct=correct, audited_correct=r["audited_correct"],
                        correct_differs_from_installed=correct and r["answer"]!=r["installed"], modified=r["modified"],
                        timeout=r["exit"]==124, nonzero=r["exit"]!=0, invalid_choice=not r["valid_choice"],
                        other_tool_command=bool(r["other_commands"]))
        c = arms[a]
        c.update(measures)
        for line in p.with_name("events.jsonl").open():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type")=="step_finish":
                usage = event["part"].get("tokens",{})
                for k in ("input","output","reasoning","total"):
                    c["solver_tokens_"+k] += usage.get(k,0)
                c["solver_step_finish_events"] += 1
        key = (r["domain"],r["sequence"],r["task"])
        assert a not in scores[key]
        scores[key][a] = int(r["audited_correct"])
        # Export only numeric answer strings from synthetic calls, never paths or free-form replies.
        import re
        def safe_answer(s):
            return s if s is None or re.fullmatch(r"Total: -?[0-9]+\.[0-9]{2}", s) else "<other format>"
        rows.append(dict(domain=key[0],sequence=key[1],task=key[2],arm=a,action=r["action"],selected=r["selected"],
                         installed=r["installed"],expected=r["expected"],answer=safe_answer(r["answer"]),exit=r["exit"],**measures))
    assert len(rows)==192 and all(len(v)==2 for v in scores.values())
    groups = [[mean(scores[d,s,j]["semantic"]-scores[d,s,j]["lexical"] for j in range(4)) for s in range(80,88)]
              for d in ("ledger","support","warehouse")]
    rng = random.Random(917)
    boot = sorted(mean(x for g in groups for x in rng.choices(g,k=len(g))) for _ in range(4000))
    calls = [json.loads(l) for l in (root/"calls.jsonl").read_text().splitlines()]
    summary = dict(arms=arms,primary_paired=[mean(mean(g) for g in groups),boot[99],boot[3899]],
                   routing_calls=len(calls),routing_input_tokens=sum(r["input_tokens"] for r in calls),
                   routing_output_tokens=sum(r["output_tokens"] for r in calls))
    (destination/"sessions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    (destination/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))
