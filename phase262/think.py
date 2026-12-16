"""Alternative experience generator. Scratch fields are only used in the source policy."""

from pathlib import Path
import time, json, re
from options import clean
from engine import Generator
from collect import ask, record, Batch, pool


def plan(s):
    return (
        s.replace("Reply with only the command on one line.", "").rsplit("Your next command:", 1)[0]
        + "You can teleport to a different room to search. Focus is a submission, not a way to search. "
        "Use the exact target object, not another object of a similar type or a place. "
        "Think about the current step before acting. Return exactly three short lines:\n"
        "Need: next unmet requirement in under ten words\n"
        "Evidence: what is visible now, or where to look, under twelve words\n"
        "Command: one specific simulator command without comments"
    )


def parse(s):
    a = re.findall(r"(?im)^\s*[*# ]*(?:command|action|next command)[*: ]+(.+)$", s)
    return clean(a[-1] if a else s.strip().splitlines()[-1] if s else "")


def main():
    root = Path(__file__).parent
    cfg = json.loads((root / "setup.json").read_text())
    src = pool()
    tasks = [(k, p["train"][i]) for i in cfg["indices"] for k, p in src.items()]
    m = Generator(cfg["size"])
    b = Batch(10)
    marks = []
    try:
        for j in range(0, len(tasks), 10):
            batch = tasks[j : j + 10]
            games = b.games(batch)
            records = [[] for _ in batch]
            for turn in range(18):
                active = [i for i, g in enumerate(games) if not g.done]
                if not active:
                    break
                prompts = [plan(ask(games[i].view, games[i].past)) for i in active]
                picks = m.generate(prompts, 74, ["\n\n"])
                for i, answer in zip(active, picks, strict=True):
                    pick = parse(answer)
                    row = record(games[i], pick, pick)
                    row["format"] = bool(re.search(r"(?im)^.*command\s*:", answer))
                    records[i].append(row)
            for (task, v), rows, g in zip(batch, records, games, strict=True):
                marks.append(g.measure())
                with (root / "plan.jsonl").open("a") as f:
                    f.write(json.dumps(dict(task=task, v=v, rows=rows)) + "\n")
            (root / "progress.json").write_text(json.dumps(dict(done=len(marks))))
            print("batch", len(marks), round(time.time() - b.start, 1), m.stats, flush=True)
        (root / "complete.json").write_text(
            json.dumps(dict(stats=m.stats, marks={"plan": marks}, elapsed=time.time() - b.start))
        )
        print("complete", m.stats, flush=True)
    finally:
        b.close()
