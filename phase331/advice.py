"""One legal suggestion for a visible two-item goal. No terminal or reward inputs."""
import json
from pathlib import Path
import random
import re

from options import graph, _bank, _rooms, _score


def build():
    """Pool historical training observations, counting each room/parent/place once."""
    folder = Path("../trial328")
    rooms = _rooms(folder, 3)
    history = {}
    for f, group in enumerate(rooms):
        counts = [0] * 4
        for ep in json.loads((folder / "output" / f"x{f}.json").read_text()):
            q = ep["q"]
            if q not in range(4) or ep.get("f", f) != f:
                raise ValueError("unexpected historical training group")
            counts[q] += 1
            for location, contents in graph(ep).items():
                history.setdefault((group[q], (f, q), location), set()).update(contents)
        if counts != [4] * 4:
            raise ValueError("incomplete historical training group")
    return _bank(history, None)


_GOAL = re.compile(
    r"(?:(?:your task is to|task):\s*)?(?:put|place|find|take|pick up) "
    r"(?:two|2) ([\w-]+) (?:and (?:put|place|move) (?:them|both) )?"
    r"(?:in/on|on/in|on|in|into|to) (?:(?:a|an|the|some) )?([\w-]+)[.!]?"
)
_TAKE = re.compile(r"take ([\w-]+ \d+) from ([\w-]+ \d+)")
_MOVE = re.compile(r"(?:move|put) ([\w-]+ \d+) (?:to|in/on|on|in|into) ([\w-]+ \d+)")


def _noun(word, known):
    if word in known:
        return word
    forms = []
    for suffix, ending in (("ies", "y"), ("ves", "fe"), ("ves", "f"),
                           ("es", ""), ("s", "")):
        if word.endswith(suffix):
            forms.append(word[:-len(suffix)] + ending)
    return next((v for v in forms if v in known), word)


def _track(steps, menu):
    """Track instances by exact IDs. Only affirmative public receipts change custody."""
    locations, delivered, visited, opened, closed = {}, {}, set(), set(), set()
    held = source = here = ""

    def visible(commands):
        for c in commands:
            m = _TAKE.fullmatch(c)
            if m:
                locations[m[1]] = m[2]
            elif c.startswith("open "):
                closed.add(c[5:])

    for s in steps:
        visible(s["menu"])
        a = s["act"]
        obs = " ".join((s["obs"] or "").lower().split())
        if a not in s["menu"] or not obs:
            continue
        pick, place = _TAKE.fullmatch(a), _MOVE.fullmatch(a)
        if pick and obs.startswith((f"you pick up the {pick[1]} from ", f"you take the {pick[1]} from ")):
            held, source = pick[1], pick[2]
            locations.pop(held, None)
            # A model can undo its own earlier delivery.
            delivered.pop(held, None)
        elif place and re.match(
                r"you (?:put|move|place) (?:the )?" + re.escape(place[1]) +
                r" (?:in/on|on|in|to|into) (?:the )?" + re.escape(place[2]) + r"\b", obs):
            delivered[place[1]] = locations[place[1]] = place[2]
            held = source = ""
        elif a.startswith("go to ") and a[6:] in obs:
            here = a[6:]
            visited.add(here)
        elif a.startswith("open ") and a[5:] in obs:
            here = a[5:]
            visited.add(here)
            opened.add(here)
            closed.discard(here)
        if s["after"]:
            visible(s["after"])
    visible(menu)
    return locations, delivered, held, source, here, visited, closed - opened


def suggest(bank, goal, menu, steps, seed):
    """Return a teacher prompt and the exact candidate command; never execute it."""
    g = _GOAL.fullmatch(" ".join(goal.lower().split()))
    if not g:
        return "", ""
    locations, delivered, held, source, here, visited, closed = _track(steps, menu)
    places = set(bank["places"])
    types = {k for v in bank["places"].values() for k in v["hits"]}
    types.update(x.split()[0] for x in locations)
    if held:
        types.add(held.split()[0])
    places.update(a.split()[2] for a in menu if a.startswith("go to "))
    places.update(p.split()[0] for p in delivered.values())
    obj, dest = _noun(g[1], types), _noun(g[2], places)
    done = {x: p for x, p in delivered.items()
            if x.startswith(obj + " ") and p.startswith(dest + " ")}
    if len(done) >= 2:
        return "", ""

    def offer(command):
        assert command in menu
        return f"One possible next step is '{command}'. Check whether it fits the current situation.", command

    moves = [(m[1], m[2], a) for a in menu if (m := _MOVE.fullmatch(a))]
    if held:
        if not held.startswith(obj + " "):
            # A non-target in hand can prevent the next pickup.
            safe = [(p != source, a) for x, p, a in moves if x == held]
            return offer(min(safe)[1]) if safe else ("", "")
        # Prefer the same destination for both instances when it is reachable.
        destinations = set(done.values())
        choices = [(p, 0, a) for x, p, a in moves if x == held and p.startswith(dest + " ")]
        choices += [(a[5:], 1, a) for a in menu if a.startswith("open " + dest + " ")]
        choices += [(a[6:], 2, a) for a in menu if a.startswith("go to " + dest + " ") and a[6:] != here]
        if choices:
            return offer(min(choices, key=lambda v: (v[0] not in destinations, v[1], v[2]))[2])
        return "", ""

    # An earlier menu may have exposed two candidates before the first trip.
    remaining = {x: p for x, p in locations.items() if x.startswith(obj + " ") and x not in done}
    for a in menu:
        m = _TAKE.fullmatch(a)
        if m and m[1] in remaining:
            return offer(a)
    for p in remaining.values():
        if "open " + p in menu:
            return offer("open " + p)
        if p != here and "go to " + p in menu:
            return offer("go to " + p)
    if here in closed and "open " + here in menu:
        return offer("open " + here)
    for a in menu:
        if a.startswith("open ") and a[5:] in closed:
            return offer(a)
    options = [a for a in menu if a.startswith("go to ") and
               a[6:] != here and (a[6:] not in visited or a[6:] in closed)]
    if not options:
        return "", ""
    random.Random(seed).shuffle(options)
    return offer(max(options, key=lambda a: _score(bank, a, obj)))
