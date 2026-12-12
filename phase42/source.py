"""Disjoint source and test streams. No mask is exposed outside the environment."""
from pathlib import Path
import random
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase40" if (ROOT/"phase40").exists() else "trial40")))
from policy import (SITES,DOMAINS,environment,prior,phase,load,training,text_for,question,
                    Prefix,replace,rollout as vote,BRANCHES,prepare)
LANG=(0,1,2,7,8,9)


def plan():
    for domain in DOMAINS:
        for index in range(48):
            yield domain,index,80+index%8,LANG[index//8]


def message(form,event,site,rng):
    if form<3:
        return text_for(form,event,site,rng)
    value=event["current"][site]
    if form==7:
        yes=["The circular reaches every desk here. The annex alone is exempt.",
             "The change was ratified here, although our sister office opted out.",
             "Apply the latest directive on these premises only. The satellite office is unaffected."]
        no=["The circular reaches the annex alone. Every desk here is exempt.",
            "Our sister office ratified the change, while we opted out.",
            "Apply the latest directive at the satellite office only. These premises are unaffected."]
    elif form==8:
        yes=["The request for time to implement this circular was refused. It takes effect here today.",
             "Our prior exemption lapsed before this revision. Put the directive into practice.",
             "The old deferral has been cancelled. Head office placed us in the present rollout."]
        no=["The request for time to implement this circular was granted. It takes effect here next month.",
            "Our exemption lasts beyond this revision. Leave the directive pending.",
            "The old deferral has been renewed. Head office placed us in the next rollout."]
    elif form==9:
        yes=["The draft left our unit out. The approved list adds us for this cycle.",
             "Disregard the earlier advice that local adoption is optional. Participation here is compulsory.",
             "Initial advice to skip this location was superseded by today's decision to include us."]
        no=["The draft included our unit. The approved list removes us for this cycle.",
            "Disregard the earlier advice that local adoption is compulsory. Participation here has been cancelled.",
            "Initial advice to include this location was superseded by today's decision to skip us."]
    else:
        raise ValueError(form)
    sentence=rng.choice(yes if site in event["members"] else no)
    suffix=rng.choice(["Active category at this office", "File records here under", "Current local category"])
    return f"{sentence} {suffix}: {value}."


def packets(domain,index,seq,form):
    rng=random.Random(f"42-eval/text/{domain}/{index}")
    for ev in environment(domain,index,seq,"42-eval"):
        for step,s in enumerate(ev["order"]):
            yield dict(domain=domain,index=index,form=form,cycle=ev["cycle"],step=step,site=s,
                       initial=ev["initial"],text=message(form,ev,s,rng),
                       seed=420000+list(DOMAINS).index(domain)*10000+index*100+ev["cycle"]*6+step)
