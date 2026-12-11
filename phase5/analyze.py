"""Read completed per-query records and summarize paired differences by sequence."""
import json
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ORDERS = ((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
ARMS = ("literal","lexical","semantic")


def main(root):
    metrics = {}
    counts = {arm: Counter() for arm in ARMS}
    for domain in ("ledger","warehouse","support"):
        for seq in range(80,88):
            rows = json.loads((root/domain/str(seq)/"rows.json").read_text())
            assert len(rows) == 5*4*3*3
            order = ORDERS[seq%4]
            for arm in ARMS:
                selected = [r for r in rows if r["arm"]==arm]
                acc = {(t,j):mean(r["correct"] for r in selected if r["task"]==j and r["stage"]==t)
                       for t in range(5) for j in order}
                metrics[arm,domain,seq] = dict(final=mean(acc[4,j] for j in order),
                    learn=mean(acc[t,j]-acc[t-1,j] for t,j in enumerate(order,1)),
                    forget=mean(max(acc[s,j] for s in range(t,5))-acc[4,j] for t,j in enumerate(order[:3],1)))
                c = counts[arm]
                for r in selected:
                    if r["stage"]==4:
                        c["final_queries"] += 1
                        c["correct"] += r["correct"]
                        c["correct_action"] += r["action_correct"]
                        c["target_available"] += r["target_available"]
                        c["default"] += r["index"]==0
                        c["invalid"] += not r["valid_choice"]
    scores = {a:{k:mean(m[k] for (arm,_,_),m in metrics.items() if a==arm)
                 for k in ("final","learn","forget")} for a in ARMS}
    paired = {}
    for other in ("literal","lexical"):
        rng = random.Random(917)
        groups = [[metrics["semantic",d,s]["final"]-metrics[other,d,s]["final"] for s in range(80,88)]
                  for d in ("ledger","support","warehouse")]
        draws = sorted(mean(v for g in groups for v in rng.choices(g,k=len(g))) for _ in range(4000))
        paired[other] = [mean(mean(g) for g in groups),draws[99],draws[3899]]
    calls = [json.loads(line) for line in (root/"calls.jsonl").read_text().splitlines()]
    print(json.dumps(dict(arms=scores, final_counts=counts, paired=paired, actual_model_calls=len(calls),
                          input_tokens=sum(r["input_tokens"] for r in calls),
                          output_tokens=sum(r["output_tokens"] for r in calls)),indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
