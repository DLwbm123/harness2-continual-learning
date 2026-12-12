"""Antecedents are constructed before observing any pending branch."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT/("phase35" if (ROOT/"phase35").is_dir() else "trial35")))
from streams import SITES, calendar, question


@dataclass
class Example:
    domain:str
    seed:int
    kind:str
    cycle:int
    step:int
    target:str
    new:str
    raw:str
    data:dict
    answer:int|None=None
    end:int|None=None


def partial(old,seen,new):
    return {s:int(v==new) for s,v in seen.items() if old[s]!=new}


def counts(history,known,target):
    agree = oppose = matches = misses = 0
    for mask in history:
        if target not in mask:
            continue
        compared = [mask[s]==v for s,v in known.items() if s in mask]
        same = sum(compared)
        diff = len(compared)-same
        if mask[target]:
            agree += same
            oppose += diff
        else:
            agree += diff
            oppose += same
        if same>0 and not diff:
            matches += mask[target]
            misses += 1-mask[target]
    return [agree,oppose,matches,misses]


def summarize(history,known,target):
    return dict(full=counts(history,known,target),recent=counts(history[-4:],known,target),
                switched=sum(known.values()),held=len(known)-sum(known.values()))


def explain(d,reverse=False):
    a,b = ('keep','switch') if reverse else ('switch','keep')
    def describe(p):
        yes,no,up,stay = p
        return (f"Pair votes: switch {yes}, keep {no}. "
                f"Consistent precedents: switch {up}, keep {stay}. ")
    return (f"Predict an unvisited office's decision. In the current update {d['switched']} "
            f"offices switched and {d['held']} kept their old value. "
            "A past office pair votes for the action implied by repeating its same or opposite behavior. "
            "All past rounds: "+describe(d["full"])+"Last four: "+describe(d["recent"])+
            f"Reply A for {a}, B for {b}.\nAnswer:")


def sequence(domain,seed,kind):
    history,hard = [],[]
    for initial,cycle,step,site,value in calendar(domain,seed,kind,"36"):
        if cycle==step==0:
            old = dict.fromkeys(SITES,initial)
        if step==0:
            seen,here = {},[]
        seen[site] = value
        for x in here:
            if x.target==site:
                assert x.step<step and x.answer is None
                x.answer = int(value!=x.new)
                x.end = step
        changed = {s for s in seen if old[s]!=seen[s]}
        if changed:
            values = {seen[s] for s in changed}
            assert len(values)==1
            new = next(iter(values))
            known = partial(old,seen,new)
            if cycle>=4:
                for target in SITES:
                    if target in seen or old[target]==new:
                        continue
                    raw=question(domain,target,old[target],new,changed,set(seen)-changed,hard)
                    here.append(Example(domain,seed,kind,cycle,step,target,new,raw,
                                        summarize(history,known,target)))
        if step==5:
            assert changed and all(x.answer in (0,1) for x in here)
            old = seen.copy()
            history.append(known)
            hard.append(changed)
            if here:
                yield here


def groups():
    for domain,first,n in (("ledger",3700,18),("warehouse",3800,9)):
        for i in range(n):
            yield from sequence(domain,first+i,("stable","regroup","random")[i%3])
