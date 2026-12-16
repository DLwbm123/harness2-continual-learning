"""Batched simulator and two development-only trajectory sources."""

from pathlib import Path
import json, time
from engine import Generator
from world import connect, Game
from options import render, clean

NOTICE = (
    "The command 'focus on' commits to a choice. A wrong choice can end the episode. "
    "If the target is not present, explore before committing. "
)


def ask(v, past, memo=""):
    return NOTICE + render(v, past, memo)


def review(q, draft, notes=""):
    return (
        q.rsplit("Your next command:", 1)[0]
        + f"Proposed command: {draft}\n"
        + (f"Related situations, which may differ:\n{notes}\n" if notes else "")
        + "Check whether the proposal is grounded in the current room or inventory and advances the next unmet step. "
        "Distinguish the actual goal object from a location, tool, or container mentioned in its description. "
        "If the proposal repeats an unproductive action or commits to an unsupported target, replace it. "
        "Reply with exactly one command, keeping the proposal if suitable. Command:"
    )


def pool():
    data = json.loads(Path("trial264/pool.json").read_text())
    d = {k: v for k, v in data.items() if len(v["train"]) >= 10 and len(v["dev"]) >= 5}
    assert len(d) == 23
    return d


class Batch:
    def __init__(self, count):
        self.envs = []
        for _ in range(count):
            self.envs.append(connect())
        self.start = time.time()

    def close(self):
        for e in self.envs:
            e.close()

    def games(self, tasks):
        assert len(tasks) <= len(self.envs)
        return [Game(env, k, v, "easy") for env, (k, v) in zip(self.envs, tasks)]


def record(g, guessed, proposal):
    v = g.view
    q = ask(v, g.past)
    row = dict(
        q=q,
        guess=guessed,
        pick=proposal,
        legal=proposal in v["valid"],
        proposed_legal=guessed in v["valid"],
        seen=any(a == proposal for a, b in g.past[-4:]),
        goal=v["goal"],
    )
    g.play(proposal)
    row.update(
        obs=g.view["obs"][:280], changed=(g.view["scene"], g.view["bag"]) != (v["scene"], v["bag"])
    )
    return row


def collect(m, b, tasks, mode, callback=None):
    games = b.games(tasks)
    records = [[] for _ in games]
    for j in range(18):
        active = [i for i, g in enumerate(games) if not g.done]
        if not active:
            break
        q = [ask(games[i].view, games[i].past) for i in active]
        drafts = [clean(s) for s in m.generate(q, 26, ["\n"])]
        if mode == "plain":
            choices = drafts
        else:
            prompts = [
                review(s, a, callback(tasks[i][0], games[i], s, a) if callback else "")
                for i, s, a in zip(active, q, drafts, strict=True)
            ]
            choices = [clean(s) for s in m.generate(prompts, 26, ["\n"])]
        for i, a, c in zip(active, drafts, choices, strict=True):
            records[i].append(record(games[i], a, c))
    metrics = [g.measure() for g in games]
    return records, metrics


def main():
    root = Path(__file__).parent
    cfg = json.loads((root / "setup.json").read_text())
    src = pool()
    tasks = [(k, p["train"][i]) for i in cfg["indices"] for k, p in src.items()]
    m = Generator(cfg["size"])
    b = Batch(10)
    diag = {}
    try:
        for mode in ("plain", "review"):
            diag[mode] = []
            for j in range(0, len(tasks), 10):
                batch = tasks[j : j + 10]
                records, marks = collect(m, b, batch, mode)
                for (task, v), rows, summary in zip(batch, records, marks, strict=True):
                    diag[mode].append(summary)
                    with (root / f"{mode}.jsonl").open("a") as f:
                        f.write(json.dumps(dict(task=task, v=v, rows=rows)) + "\n")
                print(
                    "batch",
                    mode,
                    len(diag[mode]),
                    "time",
                    round(time.time() - b.start, 1),
                    "calls",
                    m.stats["calls"],
                    flush=True,
                )
            (root / "progress.json").write_text(json.dumps(diag))
        (root / "complete.json").write_text(
            json.dumps(dict(stats=m.stats, marks=diag, elapsed=time.time() - b.start))
        )
        print("complete", m.stats, flush=True)
    finally:
        b.close()


if __name__ == "__main__":
    main()
