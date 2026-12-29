"""Public-interaction memories. No evaluator, label or rollout endpoint inputs."""
import re
from collections import defaultdict


def _words(goal):
    return set(re.findall(r"[a-z0-9]+", goal.lower()))


def _held(actions):
    held = None
    for act in actions:
        w = act.lower().split()
        if len(w) >= 3 and w[0] == "take":
            held = w[1:3]
        elif len(w) >= 3 and w[0] in ("put", "move") and w[1:3] == held:
            held = None
    return held


# These describe possible events. A transition must actually have occurred in
# independent layouts for the corresponding statement to be shown.
_CASES = {
    "take": "Taking an available item named in the goal",
    "open": "Opening a previously untried container when the requested item was unavailable",
    "bring": "Going to a location named in the goal while carrying the requested item",
    "search": "Visiting an untried location while looking for the requested item",
}
_EFFECTS = {
    "place": "a placement option for that item",
    "take": "a take option for an item named in the goal",
    "open": "an option to open the location",
}
_ORDER = (("take", "place"), ("open", "take"), ("bring", "place"),
          ("bring", "open"), ("search", "take"), ("search", "open"))


def _matches(goal, menu, actions):
    """A decision-time predicate, independent of the next action and its effect."""
    words = _words(goal)
    held = _held(actions)
    seen = set(actions)
    targets = [a for a in menu if a.startswith("take ") and
               len(a.split()) >= 3 and a.split()[1].lower() in words]
    for a in menu:
        w = a.lower().split()
        if len(w) < 3 or a in seen:
            continue
        if held:
            if held[0] in words and w[:2] == ["go", "to"] and w[2] in words:
                yield a, "bring", held
        elif targets:
            if a in targets:
                yield a, "take", w[1:3]
        elif w[0] == "open":
            yield a, "open", None
        elif w[:2] == ["go", "to"]:
            yield a, "search", None


def _observed(effect, added, goal, act, item):
    words = _words(goal)
    for a in added:
        w = a.lower().split()
        if len(w) < 3:
            continue
        if effect == "take" and w[0] == "take" and w[1] in words:
            return True
        if effect == "place" and w[0] in ("move", "put") and w[1:3] == item:
            return True
        if effect == "open" and w[0] == "open" and w[1:] == act.lower().split()[2:]:
            return True
    return False


def fast(episodes, exclude=None):
    """One vote per layout per evidence type. Mixed rooms count on both sides."""
    evidence = defaultdict(lambda: [set(), set(), set()])
    for ep in episodes:
        q, goal, history = ep["q"], ep["goal"], []
        for step in ep["steps"]:
            act, menu, after = step["act"], step["menu"], step["after"]
            if step["valid"]:
                for candidate, kind, item in _matches(goal, menu, history):
                    if act != candidate:
                        continue
                    for case, effect in _ORDER:
                        if case != kind:
                            continue
                        if after is None:
                            verdict = 2
                        else:
                            hit = _observed(effect, set(after) - set(menu), goal, act, item)
                            verdict = 0 if hit else 1
                        evidence[(case, effect)][verdict].add(q)
            history.append(act)
    best = None
    for case, effect in _ORDER:
        key = case + "." + effect
        if exclude and exclude["key"] == key:
            continue
        pos, neg, unknown = map(len, evidence[(case, effect)])
        net = pos - neg
        if pos >= 2 and net > 0 and (best is None or net > best["net"]):
            best = dict(key=key, case=case, support=pos, contrary=neg,
                        unknown=unknown, net=net,
                        text=f"{_CASES[case]} sometimes revealed {_EFFECTS[effect]} "
                             "in the next menu. Check the current options before acting.")
    return best


def apply_card(card, goal, menu, actions):
    """The caller consumes a card on its first non-empty match per episode."""
    if card and any(case == card["case"] for _, case, _ in _matches(goal, menu, actions)):
        return card["text"]
    return ""


_ENTITY = re.compile(r"\b([a-z][a-z0-9_-]*)\s+\d+\b", re.I)
_VERDICT = re.compile(r"\byou (?:won|lost)\b|task (?:succeeded|failed|completed)", re.I)


def prompt(episode, previous=""):
    """Build a short initial/refinement prompt, independent of the task outcome."""
    goal = episode["goal"]
    words = _words(goal)
    entities = set()
    for step in episode["steps"]:
        for s in [step["act"], step["obs"] or "", *step["menu"]]:
            entities.update(name.lower() for name in _ENTITY.findall(s))
    # Mask the goal's concrete arguments before the summarizer sees any text.
    mask = {}
    for word in re.findall(r"[a-z0-9_-]+", goal.lower()):
        if word in entities & words and word not in mask:
            mask[word] = "requested item" if not mask else "requested location"

    def strip(s):
        s = _VERDICT.sub("", " ".join(s.split()))
        s = _ENTITY.sub(r"\1", s)
        return re.sub(r"\b[a-z0-9_-]+\b", lambda m: mask.get(m[0].lower(), m[0]), s, flags=re.I)

    trace = []
    for step in episode["steps"]:
        if not step["valid"]:
            trace.append("Unattributed action. Do not infer its effect.")
            continue
        observation = strip(step["obs"] or "")[:180] or "No observation available."
        trace.append(f"{strip(step['act'])} -> {observation} "
                     f"(new public milestone: {'yes' if step['gain'] > 0 else 'no'})")
    task = "Extract one reusable procedural lesson from this public interaction."
    if previous:
        task = ("Review this prior lesson against a new attempt. Reflect on missing progress "
                "and revise or replace unsupported advice. Distill the revised lesson.\n"
                "Prior lesson: " + clean(previous))
    return (task + "\nRequest: " + strip(goal) + "\nPublic record:\n" + "\n".join(trace)
            + "\nProgress hints are imperfect. A missing observation is unknown. "
              "Describe a condition, an action and how to verify its effect. "
              "Use only observed evidence. Omit the particular goal, object names, "
              "locations, numbers, and verdicts. Return only the lesson in at most 50 words.")


def clean(text):
    """Reject unfinished reasoning and remove markup, IDs and explicit verdicts."""
    text = text.rsplit("</think>", 1)[-1]
    if "<think>" in text:
        return ""
    text = re.sub(r"<\|[^>]*\|>|[*#\x60]", "", text)
    text = re.sub(r"(?im)^\s*(?:your task is to|request|goal|action|task)\s*:.*$", "", text)
    text = _ENTITY.sub(r"\1", text)
    text = re.sub(r"\b\d+\b", "", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    result = " ".join(part for part in parts if not _VERDICT.search(part))
    return " ".join(result.split()[:64])
