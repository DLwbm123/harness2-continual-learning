from pathlib import Path
import sys
import random
import math
from bisect import bisect_right
from collections import defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase80" if (ROOT/"phase80").is_dir() else "trial80")))
from setup80 import stage,WORLDS,SIZE
SEEDS=tuple(range(850,858))
PLANS=("flat","front")
OPTIONS=("long","short","learned")
ARMS=("all","initial","flat_long","flat_short","flat_learned","front_long",
      "front_short","front_margin","front_net","front_learned")


def world(seed):
    assert seed in SEEDS
    return WORLDS[int(seed>=854)]


def stream(seed):
    n=SIZE[world(seed)]
    a=list(range(n))
    random.Random(seed+10000).shuffle(a)
    return [a[t*n//7:(t+1)*n//7] for t in range(7)]


def quotas(groups):
    fixed=[len(g)//5 for g in groups[1:]]
    total=sum(fixed)
    units=[divmod(total*i,21) for i in range(6,0,-1)]
    left=total-sum(q for q,r in units)
    receive=sorted(range(6),key=lambda j:-units[j][1])[:left]
    initial=[v+int(i in receive) for i,(v,r) in enumerate(units)]
    assert sum(initial)==sum(fixed) and all(0<x<len(b) for x,b in zip(initial,groups[1:],strict=True))
    return dict(flat=[len(groups[0]),*fixed],front=[len(groups[0]),*initial])


def ratio(short,long):
    assert short>=0 and long>=0 and math.isfinite(short+long)
    return long/(short+long) if long+short else .5


class Thresholds:
    def __init__(self):
        self.net=0
        self.count=0
        self.calls=0
        self.cuts=defaultdict(int)

    def add(self,scores,truth):
        mapping=truth["table"]
        for i,(short,long,a,b) in enumerate(scores):
            if long is None:
                continue
            target=truth["receipts"][i]
            gain=int(mapping[long]==target)-int(mapping[short]==target)
            self.calls+=1
            self.net+=gain
            self.count+=abs(gain)
            if gain:
                self.cuts[ratio(a,b)]+=gain

    def weight(self):
        # On an open interval (left,right), every example at or below left chooses short.
        temperature=math.sqrt(1+self.count)
        edges=sorted(set(self.cuts)|{0.,1.})
        r=self.net
        gains=[]
        for left in edges[:-1]:
            r-=self.cuts.get(left,0)
            gains.append(r)
        bias=max([self.net,0]+gains)
        def likelihood(value):
            return math.exp((value-bias)/temperature)
        densities=[.5*likelihood(x) for x in gains]
        cum=[.25*likelihood(self.net)]
        for i,d in enumerate(densities):
            cum.append(cum[-1]+d*(edges[i+1]-edges[i]))
        total=cum[-1]+.25*likelihood(0)
        assert total>0
        def decide(b):
            k=min(bisect_right(edges,b)-1,len(edges)-2)
            return 2*(cum[k]+densities[k]*(b-edges[k]))>total
        return decide,dict(net=self.net,count=self.count,calls=self.calls,edges=len(edges),
                           always=cum[0]/total,never=.25*likelihood(0)/total)

    def select(self,scores,mode):
        decide,info=self.weight()
        out=[]
        for short,long,a,b in scores:
            use=False
            if long is not None:
                value=ratio(a,b)
                use=decide(value) if mode=="learned" else (value>.5 if mode=="margin" else self.net>=0)
            out.append(long if use else short)
        return out,info
