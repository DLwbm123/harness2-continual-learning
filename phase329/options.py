"""Search advice from earlier public training interactions. Standard library only."""
import json
import math
import random
import re
from pathlib import Path


def target(goal: str) -> str:
    """Read the object type from a live, public goal (including ALFWorld aliases)."""
    text = " ".join(goal.lower().split())
    match = re.fullmatch(
        r"(?:put|clean|cool|heat) (?:a|an|some) "
        r"(?:(?:clean|cool|hot|heated|cleaned|cooled) )?([\w-]+) "
        r"(?:and put it )?(?:in/on|in|on) .+", text)
    if not match:
        raise ValueError("unsupported public objective")
    return match[1]


def _rooms(folder, stage):
    # The split writer emits train first. Decode only its first stage+1
    # groups, without parsing later task names or other partitions.
    groups = []
    with (folder / "split.json").open(encoding="utf-8") as src:
        prefix = ""
        while not prefix.endswith("["):
            ch = src.read(1)
            if not ch or len(prefix) > 100:
                raise ValueError("missing training partition")
            prefix += ch
        if not re.fullmatch(r'\s*\{\s*"train"\s*:\s*\[', prefix):
            raise ValueError("expected the train-first split format")
        for _ in range(stage + 1):
            buf = ""
            while True:
                ch = src.read(1)
                if not ch:
                    raise ValueError("incomplete training split")
                buf += ch
                if ch == "]":
                    # These groups are flat lists of ALFWorld path strings.
                    paths = json.loads(buf.strip().removeprefix(","))
                    break
            if len(paths) != 4:
                raise ValueError("expected four training questions per family")
            groups.append([int(path.split("/", 1)[0].rsplit("-", 1)[1]) for path in paths])
    return groups


def graph(episode):
    """Observe each accessible, unedited location once. Unknown is not empty."""
    known, edited = {}, set()
    for step in episode["steps"]:
        if not step["valid"] or step["after"] is None:
            break
        cmd = step["act"].split()
        place = " ".join(cmd[-2:])
        if cmd[0] in ("take", "move", "put"):
            edited.add(place)
        if cmd[0] not in ("go", "open", "examine") or place in edited or place in known:
            continue
        menu = step["after"]
        if "open " + place in menu or not step["obs"]:
            continue
        if not re.search(r"\b" + re.escape(place) + r"\b", step["obs"].lower()):
            continue
        known[place] = {a.split()[1] for a in menu
                        if a.startswith("take ") and a.endswith(" from " + place)}
    return known


def _bank(history, omit_room):
    places = {}
    total = count = 0
    for (room, _, place), objects in history.items():
        if room == omit_room:
            continue
        entry = places.setdefault(place.split()[0], {"n": 0, "total": 0, "hits": {}})
        entry["n"] += 1
        entry["total"] += len(objects)
        for obj in sorted(objects):
            entry["hits"][obj] = entry["hits"].get(obj, 0) + 1
        count += 1
        total += len(objects)
    return {"mean": total / count if count else 0., "places": places}


def build(folder: Path, f: int) -> list[dict]:
    """Return four per-question summaries. Only episodes from stages < f are used."""
    if f not in range(4):
        raise ValueError("not a training family")
    folder = Path(folder)
    rooms = _rooms(folder, f)
    history = {}
    for stage in range(f):
        episodes = json.loads((folder / "output" / f"x{stage}.json").read_text())
        counts = [0] * 4
        for ep in episodes:
            q = ep["q"]
            if q not in range(4) or ep.get("f", stage) != stage:
                raise ValueError("unexpected training episode")
            counts[q] += 1
            room = rooms[stage][q]
            # The frozen split assigns a unique parent to (stage, q).
            for place, objects in graph(ep).items():
                history.setdefault((room, (stage, q), place), set()).update(objects)
        if counts != [4] * 4:
            raise ValueError("incomplete historical training family")
    return [_bank(history, room) for room in rooms[f]]


def _score(bank, command, obj):
    entry = bank["places"].get(command.split()[2], {})
    n = entry.get("n", 0)
    density = (entry.get("total", 0) + 2 * bank["mean"]) / (n + 2)
    hit = entry.get("hits", {}).get(obj, 0)
    return math.log1p(density) + 4 * hit / (n + 2)


def hint(bank, arm, goal, menu, actions, seed):
    """Advisory only. The caller latches the first take opportunity across turns."""
    if arm not in ("U", "H"):
        raise ValueError("unknown search arm")
    obj = target(goal)
    if any(a.startswith("take " + obj + " ") for seq in (menu, actions) for a in seq):
        return "", ""
    command = ""
    if actions and actions[-1].startswith("go to "):
        opening = "open " + actions[-1][6:]
        if opening in menu:
            command = opening
    if not command:
        seen = {a[len(prefix):] for a in actions
                for prefix in ("go to ", "open ", "examine ", "inspect ", "check ")
                if a.startswith(prefix)}
        options = [a for a in menu if a.startswith("go to ") and a[6:] not in seen]
        if not options:
            return "", ""
        random.Random(seed).shuffle(options)
        if arm == "H":
            options.sort(key=lambda a: _score(bank, a, obj), reverse=True)
        command = options[0]
    return f"One possible next step is '{command}'. Check whether it fits the current situation.", command
