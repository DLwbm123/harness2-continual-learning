"""New sequential development streams for scope decisions."""
from pathlib import Path
import json
import random
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/("phase38" if (HERE.parent/"phase38").is_dir() else "trial38")))
from bulletins import DOMAINS, SITES, Prefix, kind_seq, infer, wording, environment, prior


def format_id(i):
    return i//6 if i<18 else (i-30)//9


def render(form,ev,s,rng):
    if form<3:
        return wording(form,ev,s,rng)
    val=ev["current"][s]
    pos=[f"This branch voted against the proposed exception. It will carry out the order and file as {val}.",
         f"The new schedule lists us among the offices to which it applies. Category: {val}.",
         f"This office has opted in to the change. Treat its records as {val}."]
    neg=[f"Other branches are on the schedule. At this location the directive has no effect. Use {val}.",
         f"The proposal to add us was withdrawn. We remain under our prior policy of {val}.",
         f"We are not among the offices implementing the new scheme. Report {val}."]
    return rng.choice(pos if s in ev["members"] else neg)


def replace(text,terms,normalize):
    mapping={}
    def sub(m):
        x=m.group()
        if normalize:
            return mapping.setdefault(x,"<"+str(len(mapping))+">")
        return terms[(terms.index(x)+1)%len(terms)]
    return re.sub(r"\b(?:"+"|".join(re.escape(v) for v in terms)+r")\b",sub,text)


def question(text,s,terms):
    return ("Read one local operations bulletin. Does the office implement this cycle's order "
            "(even if it repeats a setting)? Give participates as a boolean and status as the "
            "active category. Return JSON only. "+json.dumps(dict(office=s,categories=list(terms),bulletin=text)))


def groups(i,include_truth=False,namespace="39",form=None,domain=None):
    if domain is None:
        domain="ledger" if i<18 else "warehouse"
    if form is None:
        form=format_id(i)
    rng=random.Random(f"{namespace}/phrase/{i}")
    terms=DOMAINS[domain]
    for ev in environment(domain,i,kind_seq(i),namespace):
        rows=[]
        for s in ev["order"]:
            text=render(form,ev,s,rng)
            rec=dict(index=i,form=form,cycle=ev["cycle"],site=s,prompt=question(text,s,terms),
                     key=replace(text,terms,True))
            if i<18:
                rec["twin"]=question(replace(text,terms,False),SITES[(SITES.index(s)+1)%6],terms)
            if include_truth:
                rec["truth"]=s in ev["members"]
            rows.append(rec)
        if i<18 or include_truth:
            known=infer(ev["old"],ev["current"])
            for row in rows:
                row["identified"]=known.get(row["site"])
        yield rows
