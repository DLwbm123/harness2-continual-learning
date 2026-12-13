"""Match the number of purchased observations swapped between two groups."""
from pathlib import Path
import random
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase94" if (ROOT/"phase94").is_dir() else "trial94")))
from plan94 import (SIZE,WORLDS,stage,GROUPS,schedule,count,effect,gain,deliver,Planner)
SEEDS=tuple(range(980,988))
FEW=(980,984)
PAIR=("swap","current")
TRIO=(*PAIR,"both")
ARMS=(*TRIO,"low","bounded","large","shift")
MATCHED=("swap","large","shift")
TEMP=(*MATCHED,"bounded","both")


def world(seed):
    assert seed in SEEDS
    return WORLDS[int(seed>=984)]


def stream(seed):
    n=SIZE[world(seed)]
    ids=list(range(n))
    random.Random(seed+10000).shuffle(ids)
    return [ids[t*n//7:(t+1)*n//7] for t in range(7)]


def ordered(seed,t,gaps,groups):
    cells=[[] for g in GROUPS]
    for i in sorted(range(len(gaps)),key=gaps.__getitem__):
        cells[groups[i]].append(i)
    for g,cell in enumerate(cells):
        random.Random(1000*seed+10*t+g).shuffle(cell)
    return cells


class Allocator(Planner):
    def __init__(self,mode,seed):
        assert mode in ARMS
        super().__init__(mode if mode in ("low","both") else "current",seed)
        self.mode=mode
        self.observations=[]

    def benefit(self,g,h):
        data=self.observations[-3:]
        if self.mode=="bounded":
            return gain([v[g] for v in data])-gain([v[h] for v in data])
        if self.mode=="shift":
            g,h=(g+1)%4,(h+1)%4
        return gain([v[g][h] for v in data])

    def choose(self,t,gaps):
        original,groups=super().choose(t,gaps)
        d=[gain([r[g] for r in self.now[-3:]]) for g in GROUPS]
        base=schedule(self.seed,t,gaps,d,"current")[0]
        m=len(base)//16
        cells=ordered(self.seed,t,gaps,groups)
        quota=[sum(groups[i]==g for i in base) for g in GROUPS]
        assert sorted(i for g in GROUPS for i in cells[g][:quota[g]])==base
        self.reserve=set(i for v in cells for i in v[:m])
        self.change=dict(m=m,source=None,destination=None,value=0.,count=0)
        if self.mode in ("low","current","both"):
            chosen=original
        else:
            assert base==original and len(self.observations)==max(0,t-2)
            best=0.
            offer=None
            for g in GROUPS:
                for h in GROUPS:
                    capacity=min(len(cells[g])-quota[g],quota[h]-m)
                    if g==h or capacity<m or t<3:
                        continue
                    value=d[g]-d[h]+self.benefit(g,h)
                    if value>best:
                        best=value
                        offer=g,h,capacity
            if offer is not None:
                g,h,capacity=offer
                amount=capacity if self.mode=="large" else m
                quota[g]+=amount
                quota[h]-=amount
                self.change.update(source=h,destination=g,value=best,count=amount)
            chosen=sorted(i for g in GROUPS for i in cells[g][:quota[g]])
            assert (self.change["count"] in (0,m) or self.mode=="large")
        assert len(chosen)==len(base)==len(set(chosen))
        if self.mode!="low":
            assert self.reserve<=set(chosen)
        self.change["different"]=len(set(chosen)-set(base))
        if self.mode in (*MATCHED,"bounded"):
            assert self.change["count"]==self.change["different"]
        return chosen,groups

    def subsets(self,pick,groups):
        if self.mode not in TEMP:
            return []
        equal=self.mode in MATCHED
        return [[groups[i]!=g or (equal and i not in self.reserve) for i in pick] for g in GROUPS]

    def observe(self,t,rows,groups,short,shadow,feedback):
        assert len(shadow)==(4 if self.mode in TEMP and t>=2 else 0)
        details=super().close(t,rows,groups,short,shadow if self.mode=="both" else [],feedback)
        details["change"]=self.change
        if shadow and self.mode!="both":
            previous=[z[0] for z in self.now[-2]]
            if self.mode=="bounded":
                obs=[count(previous[g],effect(short,shadow[g],feedback)) for g in GROUPS]
            else:
                # Removing h retains g. Removing g retains h. All other supervision is common.
                m=sum(previous)//16
                obs=[[count(m,effect(shadow[h],shadow[g],feedback))
                      for h in GROUPS] for g in GROUPS]
            self.observations.append(obs)
            details["comparison"]=obs
        return details
