"""A public simulator. Only historical outcomes are exposed to the feature learner."""
from dataclasses import dataclass,replace
from random import Random
from collections import Counter
from itertools import product

DOMAINS=(
    ("ledger","item",("void","pending","cleared"),("web","desk","partner")),
    ("warehouse","shipment",("returned","buffered","packed"),("rail","road","sea")),
    ("support","ticket",("resolved","open","paused"),("email","chat","phone")),
)
HINT=("Work through just this case. Find the rule for the item's office. If the exception "
      "applies use the ordinary outcome, even on a matching status. Otherwise use the "
      "special outcome only on an exact status match. Do not print your reasoning.")
FORMS=("plain","guided","rewrite","both")


@dataclass(frozen=True)
class Row:
    uid:str
    domain:int
    site:str
    other:str
    old:int
    new:int
    status:int
    exempt:int
    tag:int
    include:bool
    side:int
    order:int

    def target(self,version):
        trigger=(self.old,self.new)[version]
        hit=(self.status==trigger and self.tag!=self.exempt)
        return self.include if hit else not self.include

    def describe(self,version,form):
        topic,noun,states,tags=DOMAINS[self.domain]
        tag=tags[self.exempt]
        main=states[(self.old,self.new)[version]]
        special,normal=(("include","exclude") if self.include else ("exclude","include"))
        alt=form in ("rewrite","both")
        def clause(site,status,exception):
            if alt:
                return (f"At {site}, {normal} by default. Switch to {special} for {status} "
                        f"entries, except those tagged {exception}.")
            return (f"{site}: {special} entries whose status is {status} unless they have "
                    f"tag {exception}. {normal.capitalize()} everything else.")
        laws=[clause(self.site,main,tag),
              clause(self.other,states[self.side],tags[(self.exempt+1)%3])]
        if self.order:
            laws.reverse()
        question=(f"Review the {topic} report. Decide whether to include this {noun}.\n"
                  +"\n".join(laws)+f"\nCurrent {noun} {self.uid} at {self.site}"
                  +f": status {states[self.status]}, tag {tags[self.tag]}.")
        if form in ("guided","both"):
            question+="\n"+HINT
        return question+"\nReturn a JSON boolean called value. Include is true and exclude is false."


def history(seed,n=512):
    rng=Random(seed)
    assert n%8==0
    for d in range(3):
        for i in range(n):
            site=f"Area-{d*100+i//16:03d}"
            for_index=rng.randrange(3)
            yield Row(f"H{d}{i:05d}",d,site,f"Unit-{rng.randrange(60)}",0,1,
                      rng.randrange(3),for_index,rng.randrange(3),bool(rng.randrange(2)),
                      rng.randrange(3),rng.randrange(2)),(i//16)%2


def evaluation(seed,sites=32):
    rng=Random(seed+7000)
    assert sites%2==0
    for d in range(3):
        for k in range(sites):
            new=1+k%2
            site=f"Zone-{d*sites+k:03d}"
            other=f"Branch-{d*sites+k:03d}"
            e,side,order=rng.randrange(3),rng.randrange(3),rng.randrange(2)
            cell=list(product(range(4),(False,True)))
            rng.shuffle(cell)
            for j,(kind,flag) in enumerate(cell):
                s=(0,new,3-new,rng.choice([0,new]))[kind]
                t=e if kind==3 else rng.choice([(e+1)%3,(e+2)%3])
                yield Row(f"T{d}{k:03d}{j}",d,site,other,0,new,s,e,t,flag,side,order)


def verify(seed,sites=32):
    rows=list(evaluation(seed,sites))
    assert len(rows)==len({x.uid for x in rows})==24*sites
    counts=Counter()
    for x in rows:
        for v in (0,1):
            st=(x.old,x.new)[v]
            allowed={(s,t) for s in range(3) for t in range(3)
                     if s==st and t!=x.exempt}
            independent=((x.status,x.tag) in allowed)==x.include
            assert x.target(v)==independent
        counts[x.site,x.target(0),x.target(1)]+=1
    assert set(counts.values())=={2} and len(counts)==12*sites
    return rows
