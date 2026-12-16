"""Check whether existing action learning adds to a fixed, stronger planner."""

from collections import Counter
from pathlib import Path
import json, re, time
import torch
import torch.nn.functional as F
from attention import Student
from collect import ask, pool, Batch
from combine import probes, fit_head, patch, drift
from evaluate import write
from options import clean
from records import scenes
from sequence import ordering
from think import plan, parse

COMMAND = re.compile(r"^[ \t*#]*(?:command|action)[*# \t]*:[ \t]*(.*)$", re.I)


def spaced(tok, i):
    """One-token spelling with a single initial space, or no exact equivalent."""
    s = tok.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not s or s.strip() != s or not s.isascii() or not s[0].isalpha():
        return None
    v = " " + s
    ids = tok.encode(v, add_special_tokens=False)
    if len(ids) == 1 and tok.decode(ids, clean_up_tokenization_spaces=False) == v:
        return ids[0]
    return None


def aliases(tok, head):
    result = {}
    for b, (targets, w) in head.items():
        key = spaced(tok, b)
        if key is None or key in head:
            continue
        sub = []
        dest = []
        for j, i in enumerate(targets.tolist()):
            alt = spaced(tok, i)
            if alt is not None and alt != key:
                sub.append(j)
                dest.append(alt)
        if dest:
            assert len(dest) == len(set(dest)) and key not in result
            result[key] = (torch.tensor(dest, device=w.device), w[:, sub])
    return result


class DuringCommand:
    """Do not change planning tokens. Reset before each singleton decode."""

    def __init__(self, tok, head):
        self.tok = tok
        self.head = head
        self.alternate = aliases(tok, head)
        self.log = Counter()
        self.reset()

    def reset(self):
        self.current = ""
        self.reached = False

    def __call__(self, layer, args, out):
        assert out.ndim == 3 and out.shape[:2] == (1, 1)
        native = int(out[0, 0].argmax())
        m = COMMAND.match(self.current)
        if m:
            if not self.reached:
                self.log["command_starts"] += 1
                self.reached = True
            first = not m.group(1)
            self.log["command_positions"] += 1
            if first and native in self.alternate:
                lookup = self.alternate
                self.log["space_mapped"] += 1
            else:
                lookup = self.head
            if native in lookup:
                dest, w = lookup[native]
                h = F.normalize(args[0][0, -1].float(), dim=0)
                if w.shape[0] == 1:
                    h = torch.ones_like(h[:1])
                assert h.shape[0] == w.shape[0]
                scores = out[0, 0].float().clone()
                increment = (
                    (scores[native] - scores[dest] + 0.65) * (h @ w).clamp(0.0, 1.5)
                ).clamp_max(22.0)
                scores[dest] = scores[dest] + increment
                out = scores[None, None, :]
                self.log["eligible"] += 1
                if int(scores.argmax()) != native:
                    self.log["changed"] += 1
                    self.log["first_word_changed"] += int(first)
        else:
            self.log["untouched_positions"] += 1
        token = int(out[0, 0].argmax())
        piece = self.tok.decode(
            [token], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        self.current = (self.current + piece).split("\n")[-1]
        return out


def fresh():
    result = {}
    for k, v in pool().items():
        result[k] = v["train"][5:9]
        assert len(set(result[k])) == 4
        assert not set(result[k]) & set(v["train"][:5] + v["dev"])
    assert len(result) == 23
    return result


def evaluate(m, b, k, tests, planner, head):
    work = m.stats.copy()
    games = b.games([(k, i) for i in tests[k]])
    hook = None
    tracker = None
    log = Counter()
    if head is not None:
        if planner:
            tracker = DuringCommand(m.tok, head)
            hook = m.model.lm_head.register_forward_hook(tracker)
        else:
            hook = m.model.lm_head.register_forward_hook(patch(head, log))
    try:
        for step in range(18):
            if all(g.done for g in games):
                break
            for g in games:
                if g.done:
                    continue
                prompt = ask(g.view, g.past)
                if planner:
                    if tracker is not None:
                        tracker.reset()
                    generated = m.greedy(plan(prompt), 74, ["\n\n"])
                    log["formatted"] += int(any(COMMAND.match(s) for s in generated.splitlines()))
                    g.play(parse(generated))
                else:
                    g.play(clean(m.greedy(prompt, 26, ["\n"])))
    finally:
        if hook is not None:
            hook.remove()
    cost = m.stats - work
    if tracker is not None:
        log.update(tracker.log)
        assert log["command_starts"] <= cost["calls"]
    rows = []
    for g in games:
        result = g.measure()
        rows.append(
            dict(
                ok=result["success"],
                raw=result["end"],
                steps=result["steps"],
                first_bad=int(result["steps"] == 1 and result["end"] < 0),
                move=int(g.past[0][0].startswith(("go to ", "teleport to "))),
                capped=int(result["steps"] == 18 and not result["success"]),
            )
        )
    assert len(rows) == 4 and sum(r["steps"] for r in rows) == cost["calls"]
    return dict(task=k, items=rows, cost=cost, patch=log)


def main():
    p = Path(__file__).parent
    cfg = json.loads((p / "setup.json").read_text())
    adapted = cfg["adapted"]
    if adapted:
        assert Path("trial284/exit1").read_text().strip() == "0"
        assert json.loads(Path("trial284/complete.json").read_text())["count"] == 138
    trained = Path("trial280")
    assert (trained / "exit1").read_text().strip() == "0"
    meta = json.loads((trained / "complete.json").read_text())
    tasks = fresh()
    keys = sorted(tasks)
    sequences = ordering(keys)
    assert sequences == meta["sequences"]
    records = scenes(Path("trial267"))
    rows = list(enumerate(r for g in records.values() for r in g))
    assert len(rows) == 109
    torch.set_num_threads(2)
    begin = time.time()
    model = Student()
    events, cost = probes(model, rows)
    old = fit_head(events, keys)
    constant = fit_head([dict(r, x=torch.ones(1)) for r in events], keys)
    assert old.keys() == constant.keys()
    logs = {"base": cost}
    batch = Batch(4)
    root = p / "packs"
    root.mkdir(exist_ok=True)
    done = set()
    total = Counter()
    marked = Counter()

    def run(arm, k, head=None, o=2):
        key = f"{o}_{arm}_{keys.index(k):02d}"
        assert key not in done
        file = root / (key + ".json")
        planner = arm.startswith("P") or arm == "A"
        if file.exists():
            v = json.loads(file.read_text())
            assert (v["arm"], v["order"], v["task"]) == (arm, o, k) and len(v["items"]) == 4
        else:
            v = evaluate(model, batch, k, tasks, planner, head)
            v.update(arm=arm, order=o)
            write(file, v)
        total.update(v["cost"])
        marked.update(v["patch"])
        done.add(key)
        seconds = round(time.time() - begin, 2)
        write(p / "progress.json", dict(count=len(done), last=key, seconds=seconds))
        if len(done) < 3 or len(done) % 3 == 0:
            print("packs", len(done), key, seconds, total["calls"], flush=True)

    try:
        if not adapted:
            for k in keys:
                run("F", k)
                run("C", k, old)
            for k in keys:
                run("P", k)
                run("PC", k, old)
                run("PN", k, constant)
            for k in keys:
                run("A", k)
        else:
            for o, seq in enumerate(sequences):
                path = trained / "states" / f"{o}_S2_{keys.index(seq[-1]):02d}.pt"
                model.put(torch.load(path, weights_only=True, map_location="cpu"))
                changed, work = probes(model, rows)
                fresh_head = fit_head(changed, keys)
                logs[str(o)] = dict(cost=work, drift=drift(events, changed, keys))
                for k in keys:
                    run("PS", k, None, o)
                    run("PSg", k, old, o)
                    run("PSu", k, fresh_head, o)
        assert len(done) == 138 and marked["command_starts"] > 0
        write(
            p / "complete.json",
            dict(
                count=len(done),
                elapsed=time.time() - begin,
                stats=total,
                patch=marked,
                adapted=adapted,
                probes=logs,
                sequences=sequences,
                peak=int(torch.cuda.max_memory_allocated()),
            ),
        )
        print("complete", len(done), total, flush=True)
    finally:
        batch.close()
