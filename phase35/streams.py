"""Sequential observations. A target enters the replay buffer only on a later visit."""
from collections import Counter
from dataclasses import dataclass
import random

SITES = tuple("ABCDEF")
DOMAINS = {"ledger": ("cleared","pending","void"),
           "warehouse": ("received","shipped","damaged"),
           "support": ("open","resolved","escalated")}


@dataclass
class Item:
    prompt: str
    key: tuple
    answer: int | None = None
    revealed_at: int | None = None


def calendar(domain, seed, kind, namespace="35"):
    """Only emit the clicked office's state, never the latent set of participants."""
    rng = random.Random(f"{namespace}/{domain}/{seed}")
    names = DOMAINS[domain]
    initial = rng.choice(names)
    state = dict.fromkeys(SITES, initial)
    group = rng.sample(SITES,6)
    for block in range(2):
        if block and kind == "regroup":
            i,j = rng.randrange(3),rng.randrange(3,6)
            group[i],group[j] = group[j],group[i]
        schedule = [group[:3],group[3:]]*3 + [rng.sample(SITES,1),list(SITES)]
        rng.shuffle(schedule)
        for index, members in enumerate(schedule):
            if len(members) == 3 and kind == "random":
                members = rng.sample(SITES,3)
            new = rng.choice([x for x in names if any(state[s]!=x for s in members)])
            state.update(dict.fromkeys(members,new))
            for step,s in enumerate(rng.sample(SITES,6)):
                yield initial,block*8+index,step,s,state[s]


def question(domain,site,old,new,changed,unchanged,history):
    def format_set(mask):
        return "".join(sorted(mask)) or "-"
    counts = Counter(format_set(mask) for mask in history)
    matching = [mask for mask in history if changed<=mask and not (unchanged&mask)]
    hits = sum(site in mask for mask in matching)
    recent = ", ".join(f"{m} x{n}" for m,n in counts.items())
    return (f"Predict a {domain} rule update. Offices A-F can change together. "
            "Predict for an office before visiting it. "
            f"Past sets of changed offices with frequencies: {recent}. "
            f"Now changed: {format_set(changed)}. Now unchanged: {format_set(unchanged)}. "
            f"Office {site} changed in {hits} of {len(matching)} matching rounds. "
            f"Should {site} switch from {old} to {new}? Reply A to switch or B to keep.\nAnswer:")


def sequence(domain,seed,kind):
    history = []
    for initial,cycle,step,site,value in calendar(domain,seed,kind):
        if cycle == step == 0:
            old = dict.fromkeys(SITES,initial)
        if step == 0:
            seen, here = {}, []
        seen[site] = value
        for item in here:
            if item.key[4]==site:
                assert item.answer is None and step>item.key[3]
                item.answer = 0 if value == item.key[6] else 1
                item.revealed_at = step
        changed = {s for s in seen if seen[s]!=old[s]}
        unchanged = set(seen)-changed
        values = {seen[s] for s in changed}
        if cycle>=4 and len(values)==1:
            new = next(iter(values))
            for target in SITES:
                if target in seen or old[target]==new:
                    continue
                prompt = question(domain,target,old[target],new,changed,unchanged,history)
                here.append(Item(prompt,(domain,seed,cycle,step,target,old[target],new)))
        if step == 5:
            assert all(x.answer is not None for x in here)
            history.append(changed)
            old = seen.copy()
            if here:
                yield here


def development():
    for domain, start, n in (("ledger",3500,6),("warehouse",3600,3)):
        for i in range(n):
            yield from sequence(domain,start+i,("stable","regroup","random")[i%3])
