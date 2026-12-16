"""Fixed, task-agnostic rendering of available commands for training trials."""

import re


def terms(s):
    return set(re.findall("[a-z0-9]+", s.lower())) - set(
        "the to and of your in a you then on it some is use task at with from one for an".split()
    )


def shortlist(view, past, cap=75):
    valid = view["valid"]
    acted = {a for a, _ in past[-4:]}
    g = terms(view["goal"])
    b = terms(view["bag"]) - {"inventory", "nothing", "are", "carrying", "you"}

    def rank(a):
        w = terms(a)
        move = a.startswith(("go to ", "open door", "teleport to ", "go through "))
        highlen = 0.8 * (a.count(" ") > 6)
        penalty = 2.5 * a.startswith(
            ("examine ", "look at ", "read ", "look around", "inventory", "task description")
        )
        return (
            5 * move + 2 * len(g & w) + len(w & b) - highlen - penalty - 7 * (a in acted),
            -len(a),
        )

    return sorted(sorted(valid, key=rank, reverse=True)[:cap])


def render(view, past, memo=""):
    menu = shortlist(view, past)
    history = "\n".join(f"{a} -> {o[:160]}" for a, o in past[-8:])
    return (
        "Act in a text simulation. Carry out the stated goal step by step. "
        "Choose one executable command from the suggestions when possible. "
        "Avoid repeating a command with the same result. Reply with only the command on one line.\n"
        f"Goal: {view['goal']}\n"
        + (f"Past experience (may be unrelated):\n{memo}\n" if memo else "")
        + f"Recent actions and responses:\n{history}\nRoom: {view['scene'][:1900]}\n"
        f"Inventory: {view['bag'][:400]}\nLatest response: {view['obs'][:450]}\n"
        f"Commands: {' | '.join(menu)[:4300]}\nYour next command:"
    )


def clean(s):
    line = s.splitlines()[0] if s else ""
    return (
        re.sub("^(?:action|command|next action): *", "", line.lower()).strip(" >\"'.\x60*")[:160]
        or "look around"
    )
