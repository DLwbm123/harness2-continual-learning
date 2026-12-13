"""Control decisions and the delayed, observation-only ledger. No model or hidden labels here."""
from pathlib import Path
import math
import random
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(1,str(ROOT/("phase85" if (ROOT/"phase85").is_dir() else "trial85")))
from plan85 import stage,Thresholds,ratio,WORLDS,SIZE

SEEDS=tuple(range(940,948))
PAIRS=(940,941,944,945)
FEW=(940,944)
ACTIVE=("both","current","shift","low")
ARMS=(*ACTIVE,"later","prior","churn","trim")
DELAYED=("both","later","shift","churn","trim")
GROUPS=range(4)


def world(seed):
    assert seed in SEEDS
    return WORLDS[int(seed>=944)]


def stream(seed):
    n=SIZE[world(seed)]
    ids=list(range(n))
    random.Random(seed+10000).shuffle(ids)
    return [ids[t*n//7:(t+1)*n//7] for t in range(7)]


def gain(rows,absolute=False):
    n=sum(q[0] for q in rows)
    if not n:
        return 0.
    wins=sum(q[1] for q in rows)
    losses=sum(q[2] for q in rows)
    net=wins+losses if absolute else wins-losses
    return math.copysign(max(0.,abs(net)-math.sqrt(wins+losses))/n,net)


def count(q,d):
    return [q,d.count(1),d.count(-1)]


def schedule(seed,t,gaps,value,arm):
    n=len(gaps)
    assert all(math.isfinite(x) and x>=0 for x in gaps)
    order=sorted(range(n),key=gaps.__getitem__)
    edges=[0,n//10,n//5,2*n//5,n]
    cells=[order[a:b] for a,b in zip(edges,edges[1:])]
    groups=[-1]*n
    for g,cell in enumerate(cells):
        for i in cell:
            groups[i]=g
    b=n//5
    if arm=="low":
        return sorted(order[:b]),groups
    quotas=[b//16]*4
    assert min(quotas)>=1
    for g in sorted(GROUPS,key=lambda j:-value[j]):
        if t>=3 and arm=="trim" and value[g]<=0:
            break
        extra=min(b-sum(quotas),len(cells[g])-quotas[g])
        quotas[g]+=extra
    assert sum(quotas)<=b and (sum(quotas)==b or (arm=="trim" and t>=3))
    pick=[]
    for g,cell in enumerate(cells):
        random.Random(1000*seed+10*t+g).shuffle(cell)
        pick+=cell[:quotas[g]]
    return sorted(pick),groups


def deliver(trace,gate):
    decide,_=gate.weight()
    out=[]
    for s,l,a,b in trace:
        used=int(l is not None and decide(ratio(a,b)))
        out.append([s,l,a,b,used,l if used else s])
    return out


def effect(actual,alternative,feedback):
    table=feedback["table"]
    return [int(table[y]==z)-int(table[x]==z) for y,x,z in
            zip(actual,alternative,feedback["receipts"],strict=True)]


class Planner:
    def __init__(self,arm,seed):
        assert arm in ARMS
        self.seed=seed
        self.arm=arm
        self.gate=Thresholds()
        self.now=[]
        self.later=[]

    def values(self):
        d=[gain([r[j] for r in self.now[-3:]]) for j in GROUPS]
        b=[gain([r[j] for r in self.later[-3:]],self.arm=="churn") for j in GROUPS]
        if self.arm=="shift":
            b=b[1:]+b[:1]
        return [(d[j] if self.arm in ("current","both","shift","churn","trim") else 0.)
                +(b[j] if self.arm in DELAYED else 0.) for j in GROUPS]

    def choose(self,t,gaps):
        assert len(self.now)==t-1 and 1<=t<=6
        assert len(self.later)==(max(t-2,0) if self.arm in DELAYED else 0)
        return schedule(self.seed,t,gaps,self.values(),self.arm)

    def close(self,t,rows,groups,short,shadows,feedback):
        assert set(feedback)=={"table","receipts"}
        assert len(rows)==len(groups)==len(short)==len(feedback["receipts"])
        assert len(self.now)==t-1
        assert len(shadows)==(4 if t>=2 and self.arm in DELAYED else 0)
        effects=effect([r[5] for r in rows],[r[0] for r in rows],feedback)
        signed=[[] for _ in GROUPS]
        kept=[0]*4
        for z,r,g in zip(effects,rows,groups,strict=True):
            if r[1] is not None:
                signed[g].append(z)
                kept[g]+=r[4]
            else:
                assert not z and not r[4]
        current=[count(len(v),v) for v in signed]
        delayed=[]
        if shadows:
            delayed=[count(self.now[-1][g][0],effect(short,u,feedback))
                     for g,u in enumerate(shadows)]
            self.later.append(delayed)
        self.gate.add([r[:4] for r in rows],feedback)
        self.now.append(current)
        return dict(now=current,kept=kept,later=delayed,next=self.values())
