"""Collect local bulletins and freeze predictions before any numerical evaluation."""
import importlib.util
import json
from pathlib import Path
import random
import time
import urllib.request

HERE = Path(__file__).resolve().parent
prior = HERE.parent / ("phase27" if (HERE.parent/"phase27").is_dir() else "trial27")
spec = importlib.util.spec_from_file_location("history", prior/"experiment.py")
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)
base = history.base
SITES = tuple("ABCDEF")
ARMS = ("local", "broadcast", "confirm", "nearest", "conditional", "positive")


def regime(seq):
    return "stable" if seq < 84 else "regroup" if seq < 86 else "random"


def environment(domain, seq):
    rng = random.Random(f"34/{domain}/{seq}")
    options = base.DOMAINS[domain][1]
    initial = rng.choice(options)
    state = dict.fromkeys(SITES, initial)
    group = rng.sample(SITES, 6)
    for block in range(2):
        if block and regime(seq) == "regroup":
            i, j = rng.randrange(3), rng.randrange(3, 6)
            group[i], group[j] = group[j], group[i]
        schedule = [group[:3], group[3:]] * 3 + [rng.sample(SITES, 1), list(SITES)]
        rng.shuffle(schedule)
        for step, members in enumerate(schedule):
            if len(members) == 3 and regime(seq) == "random":
                members = rng.sample(SITES, 3)
            new = rng.choice([v for v in options if any(state[s] != v for s in members)])
            previous = state.copy()
            notes = {}
            for s in SITES:
                old = previous[s]
                if s in members:
                    state[s] = new
                    texts = [f"The board adopted this revision here. The active filter is now {new}. Previous value: {old}.",
                             f"Our unit is covered by the latest order. File under {new} as of this cycle, even if that repeats the previous setting ({old}).",
                             f"This office implements the amendment. Prior category: {old}. Authorized category for this cycle: {new}."]
                else:
                    texts = [f"This office is outside the amendment. Continue using {old}.",
                             f"The order does not cover this branch. Its standing filter of {old} remains in force.",
                             f"No rollout at this office this cycle. Keep filing under {old}."]
                notes[s] = rng.choice(texts)
            yield dict(initial=initial, cycle=block*8+step, order=rng.sample(SITES,6),
                       notes=notes, members=sorted(members), old=previous, current=state.copy())


def extract(path, domain, site, text, seed):
    if path.exists():
        return base.get(path)["parsed"]
    options = base.DOMAINS[domain][1]
    fields = {"participates":{"type":"boolean"}, "status":{"type":"string","enum":options}}
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    prompt = ("Read one local operations bulletin. Does the office implement this cycle's order "
              "(even if it repeats a setting)? Give participates as a boolean and status as the "
              "active category. Return JSON only. " + json.dumps(dict(office=site, categories=options, bulletin=text)))
    payload = dict(model="worker", messages=[dict(role="user",content=prompt)], temperature=0.4,
                   top_p=0.95, seed=seed, max_tokens=96, guided_json=schema)
    request = urllib.request.Request("http://127.0.0.1:18741/v1/chat/completions",
                                     data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
    start = time.monotonic()
    with base.OPENER.open(request,timeout=120) as response:
        data = json.load(response)
    parsed = json.loads(data["choices"][0]["message"]["content"])
    if (set(parsed)!=set(fields) or type(parsed["participates"]) is not bool
            or parsed["status"] not in options):
        raise ValueError("Invalid bulletin output")
    base.save(path, dict(parsed=parsed, usage=data["usage"], seconds=time.monotonic()-start))
    return parsed


def propose(old, masks, seen):
    """Only previous observations and this cycle's revealed prefix are available."""
    pending = [s for s in SITES if s not in seen]
    decisions = {arm:{s:old[s] for s in pending} for arm in ARMS}
    active = {s:v["status"] for s,v in seen.items() if v["participates"]}
    if len(set(active.values())) != 1:
        return decisions
    new = next(iter(active.values()))
    for arm in ("broadcast","confirm"):
        if arm == "broadcast" or len(active)>=2:
            decisions[arm] = dict.fromkeys(pending,new)
    if not masks:
        return decisions

    def mismatches(mask, positive=False):
        return sum((s in mask)!=v["participates"] for s,v in seen.items()
                   if not positive or v["participates"])

    nearest = min(reversed(masks), key=mismatches)
    for s in pending:
        if s in nearest:
            decisions["nearest"][s] = new
    for arm in ("conditional","positive"):
        weights = [(mask, 0.1**mismatches(mask, arm=="positive") * 2**(-age/8))
                   for age,mask in enumerate(reversed(masks))]
        for s in pending:
            margin = sum(w if s in mask else -w for mask,w in weights)
            if margin > 1:
                decisions[arm][s] = new
    return decisions


def collect(domain,seq):
    folder = base.ROOT/domain/str(seq)
    if (folder/"results.json").exists():
        return
    masks, events = [], []
    for item in environment(domain,seq):
        cycle = item["cycle"]
        if cycle == 0:
            old = dict.fromkeys(SITES,item["initial"])
        seen = {}
        for step,site in enumerate(item["order"]):
            seed = 340000 + list(base.DOMAINS).index(domain)*10000 + (seq-80)*100 + cycle*6 + step
            path = folder/str(cycle)/f"{site}.json"
            seen[site] = extract(path,domain,site,item["notes"][site],seed)
            if cycle>=8 and step<5:
                events.append(dict(cycle=cycle,step=step,decisions=propose(old,masks,seen)))
        masks.append([s for s,v in seen.items() if v["participates"]])
        old = {s:v["status"] for s,v in seen.items()}
        print(domain,seq,cycle+1,flush=True)
    assert len(events)==40
    base.save(folder/"results.json",events)


if __name__=="__main__":
    for seq in range(80,88):
        for domain in base.DOMAINS:
            collect(domain,seq)
    base.save(base.ROOT/"complete.json",dict(streams=24, calls=2304, queries=5760))
