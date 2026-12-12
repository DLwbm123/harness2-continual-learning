"""Matched independent flow pairs. The environment alone knows the coverage shift."""
from pathlib import Path
from functools import lru_cache
import sys
import random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase42" if (ROOT/"phase42").exists() else "trial42")))
from source import (phase,load,prior,DOMAINS,SITES,environment,message,question,
                    Prefix,replace)
from posterior import Filter,base,expand,MODE,VOTE,vote,normalize,WIDTH

SIDES=("repeat","shift")
EXTRA={"adapt":"dual","diffuse":"dual","adapt_state":"none","adapt_memory":"memory"}
STYLE=(0,7,10)


def plan():
    for d in DOMAINS:
        for i in range(24):
            yield d,i,80+i%8,STYLE[i//8]


def worlds(d,i,k,side):
    assert side in SIDES
    rng=random.Random(f"44-eval/change/{d}/{i}")
    order=rng.sample(SITES,len(SITES))
    for ev in environment(d,i,k,"44-eval"):
        if side=="repeat" or ev["cycle"]<8:
            state=ev["current"].copy()
            yield ev
            continue
        members=ev["members"].copy()
        value=ev["current"][members[0]]
        if len(members)==3:
            if order[0] in members:
                members.remove(order[0])
            else:
                members.append(order[0])
        if all(state[s]==value for s in members):
            value=rng.choice([v for v in DOMAINS[d] if any(state[s]!=v for s in members)])
        old=state.copy()
        state.update(dict.fromkeys(members,value))
        yield dict(cycle=ev["cycle"],order=ev["order"],initial=ev["initial"],members=sorted(members),
                   old=old,current=state.copy())


def fresh(event,s,rng):
    value=event["current"][s]
    yes=["The district memo was general, and today's local confirmation names this office among the adopters.",
         "Proceed here with the change. The moratorium concerns another location.",
         "The revised instruction reaches this desk even though the service counter was spared.",
         "Our exclusion was temporary. This week's circular now covers all staff at this branch.",
         "Adopt the change today. The suggestion that we sit this one out did not pass.",
         "The local rollout has already started. Later dates mentioned elsewhere are for training."]
    no=["The district memo was general, but today's local confirmation removes this office from the rollout.",
        "Do not proceed here with the change. The moratorium covers our location.",
        "The revised instruction reaches only the service counter. This office was spared.",
        "Our exclusion continues. This week's circular still stops short of our branch.",
        "Hold off on the change. The suggestion that we sit this one out passed.",
        "The local rollout is still pending. Today's session at this branch is for training only."]
    phrase=rng.choice(yes if s in event["members"] else no)
    return phrase+" "+rng.choice(["Applicable local category","Category to use today","Current setting"])+f": {value}."


def packets(d,i,k,style,side):
    rng=random.Random(f"44-eval/lang/{d}/{i}")
    for event in worlds(d,i,k,side):
        for step,s in enumerate(event["order"]):
            if style==10:
                text=fresh(event,s,rng)
            else:
                form=rng.choice((0,1,2) if style==0 else (7,8,9))
                # In the modified environment form zero must also use updated states.
                if form==0:
                    old,now=event["old"][s],event["current"][s]
                    yes=[f"The board adopted this revision here. The active filter is now {now}. Previous value: {old}.",
                         f"Our unit is covered by the latest order. File under {now} as of this cycle, even if that repeats the previous setting ({old}).",
                         f"This office implements the amendment. Prior category: {old}. Authorized category for this cycle: {now}."]
                    no=[f"This office is outside the amendment. Continue using {old}.",
                        f"The order does not cover this branch. Its standing filter of {old} remains in force.",
                        f"No rollout at this office this cycle. Keep filing under {old}."]
                    text=random.Random(f"44-eval/word/{d}/{i}/{event['cycle']}/{step}").choice(
                        yes if s in event["members"] else no)
                else:
                    text=message(form,event,s,rng)
            yield dict(domain=d,index=i,form=style,cycle=event["cycle"],step=step,site=s,
                       initial=event["initial"],text=text,
                       seed=440000+list(DOMAINS).index(d)*10000+i*100+event["cycle"]*6+step)

class Transfer(Filter):
    def __init__(self,semantic=True):
        self.sources=[base(),tuple(expand([1./len(SITES)]*len(SITES)))]
        super().__init__("filter" if semantic else "state")

    def priors(self):
        if not self.runs:
            self.origins=[0,1]
            return [(.5,0,None,a) for a in self.sources]
        proposals=[]
        jump=0.
        for (weight,n,tally),origin in zip(self.runs,self.origins,strict=True):
            q=self.sources[origin]
            hazard=1./(n+2)
            jump+=weight*hazard
            pred=[(x+a)/(n+1.) for x,a in zip(tally,q)]
            proposals.append((weight*(1.-hazard),n,tally,pred))
        proposals.extend((jump/2,0,None,q) for q in self.sources)
        self.origins.extend([0,1])
        return proposals

    def source_weight(self):
        return sum(v[0] for v,k in zip(self.starts,self.origins,strict=True) if k==0)


def stream(block):
    assert len(block)==96
    modes=MODE|EXTRA
    policies={a:Filter(a) for a in MODE}
    policies.update(adapt=Transfer(),adapt_state=Transfer(False),adapt_memory=Transfer(),
                    diffuse=Filter("filter",q=tuple(expand([1./len(SITES)]*len(SITES)))))
    old=dict.fromkeys(SITES,block[0]["initial"])
    out={}
    for i,r in enumerate(block):
        cycle,step=divmod(i,6)
        assert (r["cycle"],r["step"])==(cycle,step)
        if step==0:
            seen={}
            flags={k:{} for k in VOTE+("none",)}
        s=r["site"]
        assert s not in seen
        seen[s]=r["parsed"]["status"]
        for a in VOTE:
            flags[a][s]=r[a]
        if step==5:
            for k,p in policies.items():
                p.observe(old,seen,flags[modes[k]],commit=True)
            old=seen.copy()
        elif cycle>=8:
            actions={k:p.observe(old,seen,flags[modes[k]]) for k,p in policies.items()}
            out[cycle,step]=(actions,round(policies["adapt"].source_weight(),9))
    for r in vote(block,VOTE):
        values,r["source_weight"]=out[r["cycle"],r["step"]]
        r["decisions"].update({k:v[r["target"]] for k,v in values.items()})
        yield r


def rollout(records):
    for start in range(0,len(records),96):
        block=records[start:start+96]
        d,i,f=(block[0][k] for k in ("domain","index","form"))
        assert all((x["domain"],x["index"],x["form"])==(d,i,f) for x in block)
        for row in stream(block):
            yield dict(domain=d,index=i,form=f,**row)

def unpack(rows,side):
    assert side in SIDES and len(rows)%144==0
    result=[]
    for i in range(0,len(rows),144):
        result.extend(rows[i:i+48])
        start=i+(48 if side=="repeat" else 96)
        result.extend(rows[start:start+48])
    return result
