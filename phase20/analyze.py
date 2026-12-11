"""Score delayed delivery and paired changes across two library snapshots."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean
import sys


def category(value, row):
    if row["exit"] or row["modified"]:
        return "rejected"
    if value is None:
        return "missing"
    return "correct" if value == row["expected"] else "wrong"


def main(src, dst):
    units = defaultdict(dict)
    totals = defaultdict(Counter)
    rows = []
    for path in sorted(src.glob("*/*/*/*/outcome.json")):
        r = json.loads(path.read_text())
        when = path.relative_to(src).parts[0]
        arm = r["arm"]
        key = (r["domain"], r["sequence"], r["task"])
        agent = category(r["answer"], r)
        final = category(r["runtime_answer"] if r["runtime_attempt"] else r["answer"], r)
        assert (when, arm) not in units[key]
        units[key][when, arm] = int(final == "correct")
        usage = Counter()
        for line in (path.parent/"events.jsonl").read_text().splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "step_finish":
                usage["steps"] += 1
                tokens = event["part"].get("tokens", {})
                for name in ("input", "output", "reasoning"):
                    usage[name+"_tokens"] += tokens.get(name, 0)
        item = dict(domain=key[0], sequence=key[1], task=key[2], when=when, arm=arm, agent=agent, final=final,
                    program_correct=r["installed"] == r["expected"], receipt=bool(r["receipts"]),
                    audited_correct=agent == "correct" and r["answer"] in r["receipts"],
                    recovered=r["runtime_attempt"], target_available=r["target_available"],
                    seconds=r["seconds"], runtime_seconds=r["runtime_seconds"], **usage)
        item.update({key: r[key] for key in ("selected", "action", "bank_size", "exit", "modified")})
        rows.append(item)
        c = totals[f"{when}_{arm}"]
        c["agent_"+agent] += 1
        c["final_"+final] += 1
        if item["recovered"]:
            c["runtime_"+final] += 1
        c.update({k:item[k] for k in ("program_correct","receipt","audited_correct","target_available","seconds","runtime_seconds")})
        c.update(usage)
    assert len(rows) == 288 and len(units) == 72
    transitions = defaultdict(Counter)
    clusters = defaultdict(list)
    for (domain, seq, task), vals in units.items():
        assert len(vals) == 4
        for arm in ("verified", "original"):
            transitions[arm][f'{vals["immediate", arm]}_to_{vals["delayed", arm]}'] += 1
        delayed = vals["delayed","verified"] - vals["delayed","original"]
        immediate = vals["immediate","verified"] - vals["immediate","original"]
        clusters[domain,seq].append((delayed, delayed-immediate))
    assert len(clusters) == 24 and all(len(v) == 3 for v in clusters.values())
    domains = sorted({d for d,_ in clusters})
    rng = random.Random(920)
    blocks = [[tuple(map(mean,zip(*clusters[d,i]))) for i in range(80,88)] for d in domains]
    boot = [[], []]
    for _ in range(4000):
        sample = [v for group in blocks for v in rng.choices(group, k=8)]
        for k in (0,1):
            boot[k].append(mean(v[k] for v in sample))
    contrasts = {}
    for k,name in enumerate(("delayed_difference","net_change_difference")):
        b = sorted(boot[k])
        contrasts[name] = [mean(v[k] for group in blocks for v in group), b[99], b[3899]]
    calls = list(map(json.loads,(src/"calls.jsonl").read_text().splitlines()))
    result = dict(arms=totals, transitions=transitions, contrasts=contrasts, routing_calls=len(calls),
                  routing_tokens={k:sum(r[k] for r in calls) for k in ("input_tokens","output_tokens")})
    dst.mkdir(parents=True,exist_ok=True)
    (dst/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    (dst/"sessions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
