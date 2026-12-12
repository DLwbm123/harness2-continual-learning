"""Filter over nonempty scopes and history lengths, updated once per fully seen round."""
from functools import lru_cache
from math import comb,isfinite
from source import SITES,training,vote

SIZE=len(SITES)
SCOPES=range(1,1<<SIZE)
WIDTH=[m.bit_count() for m in SCOPES]
BIT={s:[int(bool(m&(1<<i))) for m in SCOPES] for i,s in enumerate(SITES)}
INSIDE={s:[j for j,x in enumerate(BIT[s]) if x] for s in SITES}
MODE={"filter":"dual","stationary":"dual","frequency":"dual",
      "state":"none","filter_memory":"memory","filter_adapter":"adapter"}
VOTE=("frozen","memory","adapter","dual")


def normalize(v):
    z=sum(v)
    assert z>0 and isfinite(z)
    return [x/z for x in v]


def expand(sizes):
    return [sizes[k-1]/comb(SIZE,k) for k in WIDTH]


@lru_cache(maxsize=1)
def base():
    valid=[]
    for g in training():
        mask={r["site"]:r["identified"] for r in g if r["identified"] is not None}
        valid.append([i for i in range(len(WIDTH)) if all(BIT[s][i]==v for s,v in mask.items())])
    assert len(valid)==288 and all(valid)
    sizes=[1/SIZE]*SIZE
    for _ in range(20):
        prior=expand(sizes)
        totals=[1.]*SIZE
        for row in valid:
            prob=normalize([prior[i] for i in row])
            for i,w in zip(row,prob,strict=True):
                totals[WIDTH[i]-1]+=w
        sizes=normalize(totals)
    assert abs(sum(expand(sizes))-1)<1e-8
    return tuple(expand(sizes))


class Filter:
    def __init__(self,mode,q=None):
        self.mode=mode
        self.semantic=MODE[mode]!="none"
        self.q=base() if q is None else q
        self.runs=[]
        self.confusion=[[1.,1.],[1.,1.]]
        self.starts=self.priors()

    def priors(self):
        if not self.runs or self.mode=="frequency":
            return [(1.,0,None,self.q)]
        proposals=[]
        jump=0.
        for weight,n,tally in self.runs:
            hazard=0. if self.mode=="stationary" else 1./(n+2)
            jump+=weight*hazard
            pred=[(x+a)/(n+1.) for x,a in zip(tally,self.q)]
            proposals.append((weight*(1.-hazard),n,tally,pred))
        if jump:
            proposals.append((jump,0,None,self.q))
        return proposals

    def observe(self,old,seen,flags,commit=False):
        default={s:old[s] for s in SITES if s not in seen}
        changes={v for s,v in seen.items() if old[s]!=v}
        candidates=changes or ({v for s,v in seen.items() if flags[s]} if self.semantic else set())
        if len(candidates)!=1:
            return default
        value=next(iter(candidates))
        hard={s:int(v==value) for s,v in seen.items() if old[s]!=value}
        likelihood=[1.]*len(WIDTH)
        for site in seen:
            bits=BIT[site]
            if site in hard:
                b=hard[site]
                likelihood=[l if m==b else 0. for l,m in zip(likelihood,bits)]
            elif self.semantic:
                f=int(flags[site])
                weights=[c[f]/sum(c) for c in self.confusion]
                likelihood=[l*weights[m] for l,m in zip(likelihood,bits)]
        if not any(likelihood):
            return default
        # Keep the time mixture outside the mask posterior only for querying.
        if not commit:
            mixed=[0.]*len(WIDTH)
            for w,_,_,p in self.starts:
                for j,x in enumerate(p):
                    mixed[j]+=w*x
            prob=normalize([a*b for a,b in zip(mixed,likelihood)])
            return {s:(value if sum(prob[j] for j in INSIDE[s])>0.5+1e-12 else v)
                    for s,v in default.items()}
        assert len(seen)==SIZE
        if self.semantic:
            for site,known in hard.items():
                self.confusion[known][int(flags[site])]+=1.
        fresh=[]
        for w,n,tally,p in self.starts:
            masses=[a*b for a,b in zip(p,likelihood)]
            scale=sum(masses)
            post=[x/scale for x in masses]
            updated=post if tally is None else [x+y for x,y in zip(tally,post)]
            fresh.append((w*scale,n+1,updated))
        total=sum(w for w,_,_ in fresh)
        self.runs=[(w/total,n,t) for w,n,t in fresh]
        self.starts=self.priors()
        return {}


def stream(observed):
    assert len(observed)==96
    predictions={}
    filters={a:Filter(a) for a in MODE}
    old=dict.fromkeys(SITES,observed[0]["initial"])
    for i,r in enumerate(observed):
        cycle,step=divmod(i,SIZE)
        assert (r["cycle"],r["step"])==(cycle,step)
        if step==0:
            seen={}
            flags={x:{} for x in VOTE+("none",)}
        site=r["site"]
        assert site not in seen
        seen[site]=r["parsed"]["status"]
        for name in VOTE:
            flags[name][site]=r[name]
        if step==SIZE-1:
            for a,f in filters.items():
                f.observe(old,seen,flags[MODE[a]],commit=True)
            old=seen.copy()
        elif cycle>=8:
            predictions[cycle,step]={a:f.observe(old,seen,flags[MODE[a]]) for a,f in filters.items()}
    for row in vote(observed,VOTE):
        pos=(row["cycle"],row["step"])
        row["decisions"].update({a:v[row["target"]] for a,v in predictions[pos].items()})
        yield row


def rollout(records):
    for i in range(0,len(records),96):
        batch=records[i:i+96]
        d,k,f=(batch[0][x] for x in ("domain","index","form"))
        assert all((x["domain"],x["index"],x["form"])==(d,k,f) for x in batch)
        for r in stream(batch):
            yield dict(domain=d,index=k,form=f,**r)
