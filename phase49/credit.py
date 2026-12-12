"""Structure weights updated with the likelihood of a finished visit, once per round."""
from pathlib import Path
import sys
import random

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase46" if (ROOT/"phase46").exists() else "trial46")))
from relation import (DOMAINS,SITES,phase,load,plan,environment,prior,Prefix,question,replace,
                      fresh,message,WIDTH,normalize,base,BIT,INSIDE,Relation,SIDES,unpack,
                      rollout as previous)
from paired import Transfer

def worlds(domain,index,seq,side):
    rng=random.Random(f"49-eval/shape/{domain}/{index}")
    order=rng.sample(SITES,6)
    ring=random.Random(f"49-eval/ring/{domain}/{index}").sample(SITES,6)
    sequence=[ring[i:i+3] if i+3<=6 else ring[i:]+ring[:i+3-6] for i in (0,2,4)]*2
    rng.shuffle(sequence)
    pick=random.Random(f"49-eval/choice/{domain}/{index}/{side}")
    for ev in environment(domain,index,seq,"49-eval"):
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
    rng=random.Random(f"49-eval/lang/{d}/{i}")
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
                       seed=490000+list(DOMAINS).index(d)*10000+i*100+event["cycle"]*6+step)


def multiply(q,l):
    return [x*y for x,y in zip(q,l,strict=True)]


def mix(w,a,b):
    return [w*x+(1-w)*y for x,y in zip(a,b,strict=True)]


class Evidence:
    """Three filters share the same rules. No internal call accepts a simulator field."""
    def __init__(self,key):
        self.key=key
        self.semantic=key!="none"
        self.a=Relation("relation" if self.semantic else "relation_state")
        self.b=Transfer(self.semantic)
        self.w=.5
        self.static=.5
        self.n=0

    def complete(self,old,seen,flags):
        assert len(seen)==6
        self.a.predict(old,seen,flags,True)
        self.b.observe(old,seen,flags,True)
        assert self.a.confusion==self.b.confusion

    def update(self,old,seen,flags,final):
        default={s:old[s] for s in SITES if s not in seen}
        outputs=("switch","equal","static","between","forced_a","forced_b") if self.key=="dual" else (self.key,)
        changes={v for s,v in seen.items() if old[s]!=v}
        candidates=changes or ({v for s,v in seen.items() if flags[s]} if self.semantic else set())
        if len(candidates)!=1:
            if final:
                self.complete(old,seen,flags)
            return dict.fromkeys(outputs,default),self.w
        value=next(iter(candidates))
        like=[1.]*len(WIDTH)
        for s,v in seen.items():
            if old[s]!=value:
                like=[x if bit==int(v==value) else 0. for x,bit in zip(like,BIT[s])]
            elif self.semantic:
                rates=[t[int(flags[s])]/sum(t) for t in self.a.confusion]
                like=[x*rates[bit] for x,bit in zip(like,BIT[s])]
        if not any(like):
            if final:
                self.complete(old,seen,flags)
            return dict.fromkeys(outputs,default),self.w
        prior_b=[0.]*len(like)
        for prob,_,_,group in self.b.starts:
            for j,m in enumerate(group):
                prior_b[j]+=prob*m
        term_a=multiply(self.a.pred,like)
        term_b=multiply(prior_b,like)
        za,zb=sum(term_a),sum(term_b)
        assert za>0 and zb>0
        def after(w):
            return w*za/(w*za+(1-w)*zb)
        post=after(self.w)
        if final:
            self.n+=1
            jump=1./(self.n+2)
            self.static=after(self.static)
            self.w=(1-jump)*post+.5*jump
            self.complete(old,seen,flags)
            return {},post
        def apply(p):
            return {s:(value if sum(p[j] for j in INSIDE[s])>.5+1e-12 else v)
                    for s,v in default.items()}
        current=apply(normalize(mix(self.w,term_a,term_b)))
        if self.key!="dual":
            return {self.key:current},post
        pa,pb=normalize(term_a),normalize(term_b)
        return dict(switch=current,equal=apply(normalize(mix(.5,term_a,term_b))),
                    static=apply(normalize(mix(self.static,term_a,term_b))),
                    between=apply(mix(self.w,pa,pb)),forced_a=apply(pa),forced_b=apply(pb)),post


def rollout(records):
    for start in range(0,len(records),96):
        block=records[start:start+96]
        assert len(block)==96
        policies={k:Evidence(k) for k in ("dual","none","memory")}
        old=dict.fromkeys(SITES,block[0]["initial"])
        values={}
        for j,c in enumerate(block):
            cycle,step=divmod(j,6)
            if step==0:
                seen={}
                flags={k:{} for k in policies}
            s=c["site"]
            assert (c["cycle"],c["step"])==(cycle,step) and s not in seen
            seen[s]=c["parsed"]["status"]
            flags["dual"][s]=c["dual"]
            flags["memory"][s]=c["memory"]
            if step==5 or cycle>=8:
                results={}
                credit=policies["dual"].w
                for k,m in policies.items():
                    local,w=m.update(old,seen,flags[k],step==5)
                    if k=="dual":
                        current=w
                    if k=="dual":
                        results.update(local)
                    elif step!=5:
                        results["switch_state" if k=="none" else "switch_memory"]=local[k]
                if step!=5:
                    values[cycle,step]=results,round(credit,9),round(current,9)
            if step==5:
                old=seen.copy()
        for r in previous(block):
            v,credit,current=values[r["cycle"],r["step"]]
            site=r["target"]
            assert v["forced_a"][site]==r["decisions"]["relation"]
            assert v["forced_b"][site]==r["decisions"]["adapt"]
            r["decisions"].update({k:row[site] for k,row in v.items() if not k.startswith("forced_")})
            yield dict(credit=credit,current=current,**r)
