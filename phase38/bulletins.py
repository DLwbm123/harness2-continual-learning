"""Source of local bulletins and separately generated held-out participation keys."""
from pathlib import Path
import sys
import random
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/("phase37" if (HERE.parent/"phase37").exists() else "trial37")))
from context import DOMAINS,SITES,environment,prior


def kind_seq(index):
    return (80,84,86)[index%3]


def wording(form,ev,s,rng):
    if form==0:
        return ev["notes"][s]
    actual=ev["current"][s]
    previous=ev["old"][s]
    if form==1:
        positive=[f"This location is in scope. The new list specifies {actual} for this branch.",
                  f"Central dispatch included this location in the rollout. Use {actual}, replacing the prior setting of {previous}.",
                  f"This cycle's directive is binding on our team. Process under {actual}."]
        negative=[f"This location is excluded from the current order. Continue filing as {actual}.",
                  f"The office is exempt this cycle. The authorized category stays {actual}.",
                  f"Headquarters did not designate us for this rollout. File under {actual} as before."]
    elif form==2:
        positive=[f"The exemption request was denied. Follow this amendment here under {actual}.",
                  f"Our office is on the distribution list for implementation. Record {actual}.",
                  f"Supervisors confirmed adoption here, including the classification {actual}."]
        negative=[f"The exemption request was granted. Our existing category {actual} still applies.",
                  f"Although the circular reached us, its scope stops short of this office. Retain {actual}.",
                  f"Implementation here is postponed until a later wave. For this cycle retain {actual}."]
    else:
        raise ValueError(form)
    return rng.choice(positive if s in ev["members"] else negative)


def infer(old,seen):
    values={v for s,v in seen.items() if old[s]!=v}
    if len(values)!=1:
        return {}
    new=next(iter(values))
    return {s:v==new for s,v in seen.items() if old[s]!=new}


def questions(index,domain,form,namespace="38"):
    rng=random.Random(f"{namespace}/phrase/{index}")
    for ev in environment(domain,index,kind_seq(index),namespace):
        old,seen=ev["old"],{}
        rows=[]
        for s in ev["order"]:
            text=wording(form,ev,s,rng)
            prompt=("Read one local operations bulletin. Does the office implement this cycle's order "
                    "(even if it repeats a setting)? Give participates as a boolean and status as the "
                    "active category. Return JSON only. "+json.dumps(dict(office=s,categories=list(DOMAINS[domain]),bulletin=text)))
            rows.append(dict(index=index,cycle=ev["cycle"],site=s,form=form,prompt=prompt))
            seen[s]=ev["current"][s]
        labels=infer(old,seen)
        for row in rows:
            s=row["site"]
            row["naive"]=seen[s]!=old[s]
            row["identified"]=labels.get(s)
        yield rows


def partition(first,last):
    for index in range(first,last):
        form=(index//9 if index<18 else (index-18)//9)
        yield from questions(index,"ledger" if index<18 else "warehouse",form)


def evaluation_keys():
    for index in range(18,45):
        for ev in environment("warehouse",index,kind_seq(index),"38"):
            for site in ev["order"]:
                yield index,ev["cycle"],site,site in ev["members"]


class Prefix:
    """Fix the output syntax, leaving the true/false choice to the native LM."""
    def __init__(self,tokenizer):
        self.orig=tokenizer
        self.extra=tokenizer.encode('{"participates":',add_special_tokens=False)

    def apply_chat_template(self,*args,**kwargs):
        return self.orig.apply_chat_template(*args,**kwargs)+self.extra
