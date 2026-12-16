"""Local query drafts and one round of execution-conditioned review, learner split only."""

from pathlib import Path
import json, time
from collections import Counter
from database import DATA, question, revision, execute, extract
from engine import Generator


def main():
    p = Path(__file__).parent
    cfg = json.loads((p / "setup.json").read_text())
    tasks = json.loads((DATA / "learn.json").read_text())
    assert len(tasks) == 11 and all(len(t) == 12 for t in tasks.values())
    m = Generator(cfg["size"], context=12288)
    start = time.time()
    logs = {}
    for task, items in tasks.items():
        prompts = [question(task, x) for x in items]
        drafts = [extract(o) for o in m.generate(prompts, 256)]
        checks = [execute(task, s)[0] for s in drafts]
        revised = [
            extract(o)
            for o in m.generate(
                [revision(q, s, h) for q, s, h in zip(prompts, drafts, checks)], 256
            )
        ]
        after = [execute(task, s)[0] for s in revised]
        stat = Counter()
        for row, a, b, ca, cb in zip(items, drafts, revised, checks, after, strict=True):
            yes = lambda h: h in ("has rows", "only nulls", "no rows")
            stat.update(
                n=1,
                initial_ok=int(yes(ca)),
                revised_ok=int(yes(cb)),
                fixed=int(not yes(ca) and yes(cb)),
                changed=int(" ".join(a.split()).lower() != " ".join(b.split()).lower()),
                recovered=int(ca != "has rows" and cb == "has rows"),
                lost=int(ca == "has rows" and cb != "has rows"),
            )
            with (p / "bank.jsonl").open("a") as f:
                f.write(
                    json.dumps(dict(task=task, i=row["i"], draft=a, review=b, before=ca, after=cb))
                    + "\n"
                )
        logs[task] = stat
        (p / "progress.json").write_text(json.dumps(logs))
        print("block", len(logs), round(time.time() - start, 1), dict(stat), flush=True)
    (p / "complete.json").write_text(
        json.dumps(dict(blocks=logs, stats=m.stats, elapsed=time.time() - start))
    )
    print("done", m.stats, flush=True)
