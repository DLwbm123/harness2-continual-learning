"""Frozen sources, new text families, and a state machine that sees prefixes only."""
from pathlib import Path
import random
import sys
from collections import Counter,defaultdict

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/("phase39" if (HERE.parent/"phase39").is_dir() else "trial39")))
from corpus import groups,question,replace,Prefix
from context import DOMAINS,SITES,phase,prior,environment,prepare,load
from evidence import counts

BRANCHES=("frozen","adapter","memory","dual","shared")
LANG=(0,1,2,4,5,6)


def training():
    for i in range(18):
        yield from groups(i,namespace="40-learn")


def plan():
    for domain in DOMAINS:
        for pos,form in enumerate(LANG):
            for offset in range(8):
                yield domain,8*pos+offset,80+offset,form


def text_for(form,event,s,rng):
    if form<=2:
        from bulletins import wording
        return wording(form,event,s,rng)
    val=event["current"][s]
    prev=event["old"][s]
    if form==4:
        pos=[f"The listed sites include this office. Under the latest order the local filing category is {val}.",
             f"Our location falls under the decision, even where it repeats the prior filter {prev}. Use {val} now.",
             f"Managers authorized implementation at this site. Classify records as {val}."]
        neg=[f"The listed sites exclude this office. Its filing category remains {val}.",
             f"The committee left us out of this round. Our current filter {val} still applies.",
             f"The authorization only covers other locations. Process our records as {val}."]
    elif form==5:
        pos=[f"Do not set the directive aside. This branch must comply. Its approved filter is {val}.",
             f"The request to exempt this site failed. Local teams must apply the order under {val}.",
             f"Head office declined to release us from this cycle's requirements. Use {val} here."]
        neg=[f"Set this directive aside at our location only. Retain {val}.",
             f"The request to exempt this site succeeded. Our prior rule {val} remains in place.",
             f"Head office released us from this cycle's requirements. Use {val} under the old instructions."]
    elif form==6:
        pos=[f"Record {val}. The rollout began at our office this morning.",
             f"The final adoption roster, unlike the draft, contains our unit. Current value: {val}.",
             f"File under {val}. The notice applies to this office even when its classification would not otherwise change."]
        neg=[f"Record {val}. The rollout at our office is not due until next cycle.",
             f"The final adoption roster, unlike the draft, omits our unit. Current value: {val}.",
             f"File under {val}. Our classification is governed solely by the previous notice this cycle."]
    else:
        raise ValueError(form)
    return rng.choice(pos if s in event["members"] else neg)


def packets(domain,index,seq,form):
    rng=random.Random(f"40-eval/text/{domain}/{index}")
    for ev in environment(domain,index,seq,"40-eval"):
        for step,s in enumerate(ev["order"]):
            yield dict(domain=domain,index=index,form=form,cycle=ev["cycle"],step=step,site=s,
                       initial=ev["initial"],text=text_for(form,ev,s,rng),
                       seed=400000+list(DOMAINS).index(domain)*10000+index*100+ev["cycle"]*6+step)


def infer_scope(old,seen,flags):
    changes={v for s,v in seen.items() if v!=old[s]}
    candidates=changes or {v for s,v in seen.items() if flags[s]}
    if len(candidates)!=1:
        return None,{}
    new=next(iter(candidates))
    observed={s:int(v==new) if old[s]!=new else int(flags[s]) for s,v in seen.items()}
    return new,observed


def predict(old,seen,flags,history):
    new,known=infer_scope(old,seen,flags)
    if new is None:
        return {s:old[s] for s in SITES if s not in seen}
    result={}
    for s in SITES:
        if s in seen:
            continue
        yes,no,*_=counts(history[-4:],known,s)
        result[s]=new if yes>no else old[s]
    return result


def rollout(observed,branches=BRANCHES):
    history={a:[] for a in branches}
    added={}
    early={}
    for r in observed:
        cycle,step=r["cycle"],r["step"]
        if cycle==step==0:
            old=dict.fromkeys(SITES,r["initial"])
        if step==0:
            seen={}
            participants={a:{} for a in branches}
        assert len(seen)==step and r["site"] not in seen
        seen[r["site"]]=r["parsed"]["status"]
        for a in branches:
            participants[a][r["site"]]=r[a]
        if step==5:
            for a in branches:
                _,known=infer_scope(old,seen,participants[a])
                history[a].append(known)
            old=seen.copy()
        elif cycle>=8:
            early[cycle,step]=all(v==old[s] for s,v in seen.items())
            added[cycle,step]={a:predict(old,seen,participants[a],history[a]) for a in branches}
    for q in prepare(observed):
        key=q["cycle"],q["step"]
        v=q["info"]
        q["decisions"]["recent"]=q["new"] if v and v["recent"][0]>v["recent"][1] else q["old"]
        q["decisions"].update({a:added[key][a][q["target"]] for a in branches})
        yield {k:q[k] for k in ("cycle","step","target","decisions")}|dict(early=early[key])
