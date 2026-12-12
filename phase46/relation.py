"""Separate temporal models of how many sites change together and which ones recur."""
from pathlib import Path
from functools import lru_cache
from math import comb
import sys
import random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase44" if (ROOT/"phase44").exists() else "trial44")))
from paired import (DOMAINS,SITES,phase,load,plan,environment,prior,Prefix,question,replace,
                    stream as previous,fresh,message,WIDTH,normalize,expand,base)
from posterior import BIT,INSIDE
SIDES=("repeat","shift","overlap")
ADDED={"relation":"dual","individual":"dual","size":"dual",
       "relation_state":"none","relation_memory":"memory"}



def worlds(domain,index,seq,side):
    rng=random.Random(f"46-eval/shape/{domain}/{index}")
    order=rng.sample(SITES,6)
    ring=random.Random(f"46-eval/ring/{domain}/{index}").sample(SITES,6)
    sequence=[ring[i:i+3] if i+3<=6 else ring[i:]+ring[:i+3-6] for i in (0,2,4)]*2
    rng.shuffle(sequence)
    pick=random.Random(f"46-eval/choice/{domain}/{index}/{side}")
    for ev in environment(domain,index,seq,"46-eval"):
        if ev["cycle"]<8 or side=="repeat":
            state=ev["current"].copy()
            yield ev
            continue
        members=ev["members"].copy()
        value=ev["current"][members[0]]
        if len(members)==3:
            if side=="overlap":
                members=sequence.pop()
            elif side=="shift":
                if order[0] in members:
                    members.remove(order[0])
                else:
                    members.append(order[0])
            else:
                raise ValueError(side)
        if all(state[s]==value for s in members):
            value=pick.choice([v for v in DOMAINS[domain] if any(state[s]!=v for s in members)])
        old=state.copy()
        state.update(dict.fromkeys(members,value))
        yield dict(cycle=ev["cycle"],order=ev["order"],initial=ev["initial"],members=sorted(members),
                   old=old,current=state.copy())
    assert side!="overlap" or not sequence


def packets(d,i,k,style,side):
    rng=random.Random(f"46-eval/lang/{d}/{i}")
    for event in worlds(d,i,k,side):
        for step,s in enumerate(event["order"]):
            if style==10:
                text=fresh(event,s,rng)
            else:
                form=rng.choice((0,1,2) if style==0 else (7,8,9))
                if form==0:
                    old,now=event["old"][s],event["current"][s]
                    yes=[f"The board adopted this revision here. The active filter is now {now}. Previous value: {old}.",
                         f"Our unit is covered by the latest order. File under {now} as of this cycle, even if that repeats the previous setting ({old}).",
                         f"This office implements the amendment. Prior category: {old}. Authorized category for this cycle: {now}."]
                    no=[f"This office is outside the amendment. Continue using {old}.",
                        f"The order does not cover this branch. Its standing filter of {old} remains in force.",
                        f"No rollout at this office this cycle. Keep filing under {old}."]
                    text=rng.choice(yes if s in event["members"] else no)
                else:
                    text=message(form,event,s,rng)
            yield dict(domain=d,index=i,form=style,cycle=event["cycle"],step=step,site=s,
                       initial=event["initial"],text=text,
                       seed=460000+list(DOMAINS).index(d)*10000+i*100+event["cycle"]*6+step)


@lru_cache(maxsize=1)
def size_start():
    return tuple((1/6+sum(p for p,n in zip(base(),WIDTH) if n==k))*.5 for k in range(1,7))


class Coverage:
    def __init__(self):
        self.runs=[(1.,0,size_start())]

    def predict(self):
        return expand([sum(w*t[i]/(n+1) for w,n,t in self.runs) for i in range(6)])

    def update(self,likelihood):
        mass=[0.]*6
        for l,k in zip(likelihood,WIDTH):
            mass[k-1]+=l
        evidence=[v/comb(6,k) for k,v in enumerate(mass,1)]
        fresh=[]
        reset=0.
        weight=0.
        for w,n,count in self.runs:
            likelihoods=[c*v for c,v in zip(count,evidence)]
            posterior=normalize(likelihoods)
            updated=tuple(a+b for a,b in zip(count,posterior))
            current=w*sum(likelihoods)/(n+1)
            jump=current/(n+3)
            reset+=jump
            weight+=current
            fresh.append((current-jump,n+1,updated))
        fresh.append((reset,0,size_start()))
        self.runs=[(w/weight,n,c) for w,n,c in fresh]


class Relation:
    def __init__(self,kind):
        self.kind=kind
        self.semantic=kind!="relation_state"
        self.coverage=Coverage()
        self.confusion=[[1.,1.],[1.,1.]]
        fam=[(j,) for j in range(63)] if kind=="individual" else [(i,61-i) for i in range(31)]
        self.space=[(pair,p/6) for pair in fam for p in range(7)]
        self.time=[[1./len(self.space)]*len(self.space)]
        self.forecast()

    def forecast(self):
        self.background=self.coverage.predict()
        prior=self.background.copy()
        if self.kind!="size":
            weights=[sum(g) for g in zip(*self.time)]
            recurring=[s*prob for s,(_,prob) in zip(weights,self.space)]
            other=1-sum(recurring)
            prior=[v*other for v in self.background]
            for w,(pair,_) in zip(recurring,self.space):
                for j in pair:
                    prior[j]+=w/len(pair)
        self.pred=normalize(prior)
        assert abs(sum(self.pred)-1)<1e-7 and min(self.pred)>-1e-10

    def end(self,likelihood):
        if self.kind!="size":
            b=sum(x*y for x,y in zip(self.background,likelihood))
            data=[(1-p)*b+p*sum(likelihood[k] for k in pair)/len(pair) for pair,p in self.space]
            groups=[]
            reset=total=0.
            for n,old in enumerate(self.time):
                prob=[w*l for w,l in zip(old,data)]
                mass=sum(prob)
                reset+=mass/(n+3)
                total+=mass
                groups.append([v*(1-1./(n+3)) for v in prob])
            self.time=[[reset/(total*len(data))]*len(data)]+[[v/total for v in group] for group in groups]
        self.coverage.update(likelihood)
        self.forecast()

    def predict(self,old,seen,flags,commit):
        default={s:old[s] for s in SITES if s not in seen}
        changes={v for s,v in seen.items() if old[s]!=v}
        candidates=changes or ({v for s,v in seen.items() if flags[s]} if self.semantic else set())
        if len(candidates)!=1:
            return default
        new=next(iter(candidates))
        hard={s:int(v==new) for s,v in seen.items() if old[s]!=new}
        like=[1.]*63
        for s in seen:
            if s in hard:
                like=[x if m==hard[s] else 0. for x,m in zip(like,BIT[s])]
            elif self.semantic:
                reliability=[v[int(flags[s])]/sum(v) for v in self.confusion]
                like=[x*reliability[m] for x,m in zip(like,BIT[s])]
        if not any(like):
            return default
        if commit:
            assert len(seen)==6
            if self.semantic:
                for s,y in hard.items():
                    self.confusion[y][int(flags[s])]+=1
            self.end(like)
            return {}
        post=normalize([x*y for x,y in zip(self.pred,like)])
        return {s:(new if sum(post[j] for j in INSIDE[s])>.5+1e-12 else v) for s,v in default.items()}


def rollout(records):
    for start in range(0,len(records),96):
        block=records[start:start+96]
        d,i,f=(block[0][k] for k in ("domain","index","form"))
        assert all((x["domain"],x["index"],x["form"])==(d,i,f) for x in block)
        models={k:Relation(k) for k in ADDED}
        values={}
        old=dict.fromkeys(SITES,block[0]["initial"])
        for j,c in enumerate(block):
            cycle,step=divmod(j,6)
            assert (cycle,step)==(c["cycle"],c["step"])
            if step==0:
                seen={}
                flags={"dual":{},"memory":{},"none":{}}
            s=c["site"]
            assert s not in seen
            seen[s]=c["parsed"]["status"]
            for a in ("dual","memory"):
                flags[a][s]=c[a]
            if step==5 or cycle>=8:
                row={a:model.predict(old,seen,flags[ADDED[a]],step==5) for a,model in models.items()}
                if step!=5:
                    values[cycle,step]=row
            if step==5:
                old=seen.copy()
        for r in previous(block):
            current=values[r["cycle"],r["step"]]
            r["decisions"].update({k:v[r["target"]] for k,v in current.items()})
            yield dict(domain=d,index=i,form=f,**r)


def unpack(rows,side):
    assert side in SIDES and len(rows)%192==0
    result=[]
    for i in range(0,len(rows),192):
        result.extend(rows[i:i+48])
        start=i+48*(SIDES.index(side)+1)
        result.extend(rows[start:start+48])
    return result
