"""Fixed stream generator, installed base programs and prefix-only decision packets."""
from pathlib import Path
from collections import defaultdict
import importlib.util
import json
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
def phase(num):
    return ROOT/(("phase" if (ROOT/"phase35").exists() else "trial")+str(num))

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

sys.path.insert(0,str(phase(36)))
from evidence import SITES,summarize,partial,explain
from streams import DOMAINS
# Historical runtime reads its output root at import. No historical task is run.
args=sys.argv
try:
    sys.argv=["",str(HERE)]
    prior=load(phase(34)/"experiment.py","prior")
finally:
    sys.argv=args
assert all(tuple(prior.base.DOMAINS[d][1])==v for d,v in DOMAINS.items())


def plan(n=24):
    for domain in DOMAINS:
        for index in range(n):
            yield domain,index,80+index%8


def environment(domain,index,seq,namespace="37"):
    rng=random.Random(f"{namespace}/{domain}/{index}")
    options=DOMAINS[domain]
    initial=rng.choice(options)
    state=dict.fromkeys(SITES,initial)
    groups=rng.sample(SITES,6)
    for block in range(2):
        if block and prior.regime(seq)=="regroup":
            i,j=rng.randrange(3),rng.randrange(3,6)
            groups[i],groups[j]=groups[j],groups[i]
        schedule=[groups[:3],groups[3:]]*3+[rng.sample(SITES,1),list(SITES)]
        rng.shuffle(schedule)
        for step,members in enumerate(schedule):
            if len(members)==3 and prior.regime(seq)=="random":
                members=rng.sample(SITES,3)
            new=rng.choice([v for v in options if any(state[s]!=v for s in members)])
            old=state.copy()
            notes={}
            for s in SITES:
                prev=old[s]
                if s in members:
                    state[s]=new
                    texts=[f"The board adopted this revision here. The active filter is now {new}. Previous value: {prev}.",
                           f"Our unit is covered by the latest order. File under {new} as of this cycle, even if that repeats the previous setting ({prev}).",
                           f"This office implements the amendment. Prior category: {prev}. Authorized category for this cycle: {new}."]
                else:
                    texts=[f"This office is outside the amendment. Continue using {prev}.",
                           f"The order does not cover this branch. Its standing filter of {prev} remains in force.",
                           f"No rollout at this office this cycle. Keep filing under {prev}."]
                notes[s]=rng.choice(texts)
            yield dict(cycle=8*block+step,initial=initial,members=sorted(members),
                       notes=notes,old=old,current=state.copy(),order=rng.sample(SITES,6))


def public_stream(domain,index,seq,namespace="37"):
    for ev in environment(domain,index,seq,namespace):
        for step,s in enumerate(ev["order"]):
            yield ev["initial"],ev["cycle"],step,s,ev["notes"][s]


def states(old,readings):
    return {s:r["status"] for s,r in readings.items()}


def propose(old,hist,readings):
    seen=states(old,readings)
    values={v for s,v in seen.items() if old[s]!=v}
    if len(values)!=1:
        return None,{}
    new=next(iter(values))
    mask=partial(old,seen,new)
    return new,{s:summarize(hist,mask,s) for s in SITES if s not in seen and old[s]!=new}


def prepare(observed):
    prior_masks,history=[],[]
    for record in observed:
        step,cycle=record["step"],record["cycle"]
        if cycle==step==0:
            old=dict.fromkeys(SITES,record["initial"])
        if step==0:
            seen={}
        site=record["site"]
        assert site not in seen and len(seen)==step
        seen[site]=record["parsed"]
        if step==5:
            values=states(old,seen)
            new,_=propose(old,history,seen)
            history.append(partial(old,values,new) if new else {})
            prior_masks.append([s for s,v in seen.items() if v["participates"]])
            old=values
        elif cycle>=8:
            base=prior.propose(old,prior_masks,seen)
            new,data=propose(old,history,seen)
            for target in SITES:
                if target not in seen:
                    yield dict(cycle=cycle,step=step,target=target,
                               old=old[target],new=new,info=data.get(target),
                               decisions={a:v[target] for a,v in base.items()})


def decisions(row,frozen,learned):
    added=("vote","recent","frozen","selective","every","if_switch","if_keep")
    out=row["decisions"].copy()
    info=row["info"]
    if info is None:
        out.update(dict.fromkeys(added,row["old"]))
        return out,False
    vote=info["full"][0]>info["full"][1]
    recent=info["recent"][0]>info["recent"][1]
    conflict=vote!=recent
    flags=(vote,recent,frozen>0 if conflict else vote,learned>0 if conflict else vote,
           learned>0,True if conflict else vote,False if conflict else vote)
    out.update({k:row["new"] if flag else row["old"] for k,flag in zip(added,flags)})
    return out,conflict
