"""Collect model-selected object interactions and align edits to actual planning prefixes."""

from collections import Counter
from pathlib import Path
import json, random, re, time
import torch
import torch.nn.functional as F

from attention import Student
from collect import Batch, ask, pool
from evaluate import write
from options import terms
from planning import COMMAND
from think import plan, parse

SKIP = (
    "go ",
    "teleport ",
    "walk ",
    "move to ",
    "open door",
    "close door",
    "focus ",
    "look ",
    "examine ",
    "read ",
    "inventory",
    "task description",
    "wait",
    "help",
)


# The simulator also accepts one-word aliases and task-control commands.
BLOCKED = frozenset(
    "go teleport walk focus look examine read inventory task reset wait wait1 help".split()
)


def excluded(a):
    words = a.strip().lower().split()
    return not words or words[0] in BLOCKED or " ".join(words).startswith(SKIP)


def menu(v, used, proposed, limit=24, strict=False):
    candidates = [
        a for a in v["valid"] if a and a not in used and a != proposed and not a.startswith(SKIP)
    ]
    if strict:
        candidates = [a for a in candidates if not excluded(a)]
        assert all(a.split()[0].lower() not in BLOCKED for a in candidates)
    goal, held = terms(v["goal"]), terms(v["bag"])

    def rank(cmd):
        w = terms(cmd)
        return -2 * len(w & goal) - len(w & held), len(cmd), cmd

    first, later = {}, []
    for a in sorted(candidates, key=rank):
        verb = a.split()[0]
        if verb not in first:
            first[verb] = a
        else:
            later.append(a)
    return (list(first.values()) + later)[:limit]


def choose(model, v, past, guess, choices):
    if not choices:
        return None
    labels = {chr(ord("A") + i): a for i, a in enumerate(choices)}
    listing = "\n".join(k + ". " + a for k, a in labels.items())
    recent = "\n".join(a + " -> " + o[:125] for a, o in past[-4:])
    text = (
        "Choose one useful physical interaction in the current room for this goal. "
        "Look for an action on an object that could make the next required change. "
        "If the draft already makes that change or none of the choices helps, answer KEEP. "
        "Reply only with a single choice letter or KEEP.\n"
        f"Goal: {v['goal']}\nRoom: {v['scene'][:1900]}\nInventory: {v['bag'][:400]}\n"
        f"Recent events: {recent}\nDraft: {guess[:500]}\nChoices:\n{listing}\nChoice:"
    )
    answer = model.greedy(text, 6, ["\n"]).strip().upper()
    match = re.fullmatch(r"([A-X])[.)]?", answer)
    return labels.get(match[1]) if match else None


def visible(before, after, action, seen):
    if after in seen or before == after:
        return False
    words = terms(" ".join(action.split()[1:]))

    def freq(s):
        return Counter(re.findall("[a-z0-9]+", s.lower()))

    for a, b in zip(before, after, strict=True):
        x, y = freq(a), freq(b)
        if any(x[t] != y[t] for t in words):
            return True
    return False


class Trace:
    """Track the student's unmodified first command. Scores are discarded after each step."""

    def __init__(self, model):
        self.model = model
        self.tok = model.tok
        self.current = ""
        self.finished = False
        self.entries = []
        self.marker = ""

    @torch.no_grad()
    def __call__(self, layer, args, out):
        assert out.shape[:2] == (1, 1)
        if self.finished:
            return
        token = int(out[0, 0].argmax())
        piece = self.tok.decode(
            [token], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if COMMAND.match(self.current):
            if not self.entries:
                self.marker = self.current
            self.entries.append(
                (token, F.normalize(args[0][0, -1].float(), dim=0).cpu(), out[0, 0].detach().cpu())
            )
            if "\n" in piece or token in self.model.stop:
                self.finished = True
        self.current = (self.current + piece).split("\n")[-1]

    def records(self, task, shot, draft, proposal):
        if not self.entries or self.entries[0][0] in self.model.stop:
            return [], None
        ids = [t for t, x, s in self.entries]
        text = self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if parse(self.marker + text.split("\n")[0]) != draft:
            return [], None
        prefix = text[: len(text) - len(text.lstrip(" \t"))]
        want = self.tok.encode(prefix + proposal, add_special_tokens=False) if proposal else ids
        diff = next((i for i, (x, y) in enumerate(zip(ids, want)) if x != y), None)

        def item(i, choice):
            native, hidden, scores = self.entries[i]
            gap = float(scores[native].float() - scores[choice].float())
            assert 0 <= gap < float("inf") and torch.isfinite(hidden).all()
            return dict(
                task=task,
                shot=shot,
                x=hidden,
                neg=native,
                pos=choice,
                gap=gap,
                quality=1.0,
                position=i,
            )

        safe = [item(0, ids[0])] if diff != 0 else []
        if diff is None or ids[diff] in self.model.stop:
            return safe, None
        return safe, item(diff, want[diff])


def collect(model, game, task, shot, bank, log, strict=False):
    used = set()
    state = lambda v: (v["scene"], v["bag"])
    seen = {state(game.view)}
    for _ in range(18):
        if game.done:
            break
        v = game.view
        tracer = Trace(model)
        handle = model.model.lm_head.register_forward_hook(tracer)
        try:
            question = plan(ask(v, game.past))
            answer = model.greedy(question, 74, ["\n\n"])
        finally:
            handle.remove()
        draft = parse(answer)
        choices = menu(v, used, draft, strict=strict)
        if strict:
            log["blocked_extra"] += sum(
                not a.startswith(SKIP) and excluded(a) and a not in used and a != draft
                for a in v["valid"]
            )
            assert not any(a.split()[0].lower() in BLOCKED for a in choices)
        alt = choose(model, v, game.past, answer, choices)
        if alt is not None:
            assert alt in choices and alt in v["valid"] and alt != draft
            if strict:
                assert not excluded(alt)
        action = alt or draft
        safe, edit = tracer.records(task, shot, draft, alt)
        used.add(action)
        game.play(action)
        after = state(game.view)
        effect = bool(alt) and visible(state(v), after, action, seen)
        seen.add(after)
        log.update(
            steps=1,
            prefix=int(bool(tracer.entries)),
            requests=int(bool(choices)),
            executed=int(alt is not None),
            visible=int(effect),
            anchors=len(safe),
        )
        bank["anchors"].extend(safe)
        if edit is not None:
            assert alt and edit["pos"] != edit["neg"]
            log.update(edits=1, effective=int(effect))
            bank["edits"].append(edit)
            if effect:
                bank["verified"].append(len(bank["edits"]) - 1)


def match(bank, tasks):
    baseline = []
    yes = set(bank["verified"])
    for task in sorted(tasks):
        ids = [i for i, r in enumerate(bank["edits"]) if r["task"] == task]
        sample = random.Random("262/" + task).sample(ids, len(yes & set(ids)))
        baseline.extend(sample)
    assert len(set(baseline)) == len(yes)
    return sorted(baseline)


def gate(bank):
    yes = set(bank["verified"])
    support = {bank["edits"][i]["task"] for i in yes}
    different = len(yes - set(bank["random"]))
    failed = len(bank["edits"]) - len(yes)
    return dict(
        count=len(yes),
        tasks=len(support),
        different=different,
        rejected=failed,
        continue_run=len(yes) >= 12 and len(support) >= 4 and failed >= 5 and different >= 4,
    )


def main():
    torch.set_num_threads(2)
    p = Path(__file__).parent
    strict = json.loads((p / "setup.json").read_text()).get("strict", False)
    begin = time.time()
    data = pool()
    tasks = sorted(data)
    model = Student()
    batch = Batch(1)
    bank = dict(anchors=[], edits=[], verified=[])
    logs = {t: Counter() for t in tasks}
    try:
        for i, t in enumerate(tasks):
            for j, v in enumerate(data[t]["train"][1:3]):
                game = batch.games([(t, v)])[0]
                collect(model, game, t, j, bank, logs[t], strict=strict)
            s = round(time.time() - begin, 2)
            write(p / "progress.json", dict(count=i + 1, last=str(i), seconds=s))
            print("packs", i + 1, s, model.stats["calls"], flush=True)
        total = Counter()
        for q in logs.values():
            total.update(q)
        assert total["steps"] + total["requests"] == model.stats["calls"]
        assert total["prefix"] > 0 and total["steps"] <= 828
        if strict:
            assert total["blocked_extra"] > 0
        bank["random"] = match(bank, tasks)
        report = gate(bank)
        assert report["count"] == total["effective"]
        torch.save(bank, p / "points.pt")
        write(
            p / "complete.json",
            dict(
                count=len(tasks),
                by_task=logs,
                total=total,
                gate=report,
                stats=model.stats,
                elapsed=time.time() - begin,
            ),
        )
        print("complete", len(tasks), model.stats, flush=True)
    finally:
        batch.close()
