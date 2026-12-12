"""Offline generation only. The runtime receives notices and training receipts, never test keys."""
from pathlib import Path
from random import Random
from dataclasses import dataclass
from collections import Counter
import json
import time
from rules import DOMAINS,LETTERS,read,allowed,action,STATES

HERE=Path(__file__).resolve().parent


def phrase(s,t,k,a):
    positive,default=("include","exclude") if a<4 else ("exclude","include")
    f=a%4
    if k in (0,4):
        cond=(f"status {s} without tag {t}",f"status {s} together with tag {t}",
              f"status {s} or tag {t} or both",f"either status {s} or tag {t} but not both")[f]
        if k==0:
            return f"{positive.capitalize()} entries with {cond}. Otherwise {default}."
        return f"The default is to {default}. This changes to {positive} only for entries with {cond}."
    if k in (1,5):
        cond=(f"is {s} and is not tagged {t}",f"is {s} and has tag {t}",
              f"is {s}, carries tag {t}, or has both attributes",f"is {s} or has tag {t}, exclusively")[f]
        if k==1:
            return f"When the case {cond}, {positive}. For all others, {default}."
        return f"Staff must {positive} if the case {cond}. In any remaining situation, {default}."
    if k in (2,6):
        cond=(f"status equals {s} AND tag differs from {t}",
              f"status equals {s} AND tag equals {t}",
              f"status equals {s} OR tag equals {t} (inclusive)",
              f"status equals {s} XOR tag equals {t}")[f]
        if k==2:
            return f"IF {cond} THEN {positive}; ELSE {default}."
        return f"Use {default} except when [{cond}]. In that event use {positive}."
    if k in (3,7):
        cond=(f"the {s} cases lacking the {t} tag",f"records that are both {s} and tagged {t}",
              f"any record meeting one or both tests, {s} status and {t} tag",
              f"records meeting just one of these tests, {s} status and {t} tag")[f]
        if k==3:
            return f"Action for {cond}: {positive}. Other cases: {default}."
        return f"Adopt this procedure for {cond}: {positive}. Outside this group, {default}."
    raise ValueError(k)


def reference(a,s,t,x,y):
    # Independent truth vectors indexed in (00,01,10,11) order.
    tables=("0010","0001","0111","0110","1101","1110","1000","1001")
    return tables[a][int(x==s)*2+int(y==t)]=="1"


@dataclass
class Example:
    row:dict
    a:int
    s:int
    t:int
    style:int
    change:str

    def verify(self):
        r=self.row
        txt,s,t=read(r["d"],r["site"],r["notice"])
        assert (s,t)==(self.s,self.t)
        assert all(reference(self.a,s,t,x,y)==action(self.a,x==s,y==t) for x,y in STATES)
        if "obs" in r:
            assert allowed(r)[self.a] and not all(allowed(r))
        return self


def layout(d,site,code,s,t,form):
    labels=DOMAINS[d]
    return site+": "+phrase(labels[2][s],labels[3][t],form,code)


def make(seed=560):
    rng=Random(seed)
    for train in (True,False):
        for d in range(3):
            # 4 styles x 4 types x 8 relations x 4 repetitions per domain.
            keys=[(k,c,a,j) for k in range(4) for c in range(4) for a in range(8) for j in range(4)]
            rng.shuffle(keys)
            for order,(k,c,a,j) in enumerate(keys):
                k=k if train else k+4
                uid=f"{'X' if train else 'Y'}{d}{order:04}"
                site="Place-"+uid
                alt="Unit-"+uid
                flip=rng.randrange(2)
                s=rng.randrange(2)
                t=rng.randrange(3)
                other=rng.randrange(8)
                q=rng.randrange(3)
                m=rng.randrange(3)
                for v in (range(1) if train else range(2)):
                    active=a
                    value=s
                    side=other
                    if v:
                        if c==0:
                            value=2
                        if c==1:
                            active=4*(a//4)+(a%4+rng.randint(1,3))%4
                        if c==2:
                            active=a^4
                        if c==3:
                            side=other^4
                    lines=[layout(d,site,active,value,t,k),layout(d,alt,side,q,m,k)]
                    if flip:
                        lines.reverse()
                    msg=dict(id=uid,d=d,site=site,notice="\n".join(lines))
                    if train:
                        msg["obs"]=[[x,y,reference(active,value,t,x,y)] for x,y in rng.sample(STATES,2)]
                    yield Example(msg,active,value,t,k,("binding","operator","polarity","scope")[c]).verify()


def store(seq,dest):
    items=list(seq)
    rows=[x.row for x in items]
    assert all("obs" in x for x in rows[:1536])
    assert all("obs" not in x for x in rows[1536:])
    assert len(rows)==4608
    print("n",len(rows),"candidate sizes",Counter(sum(allowed(r)) for r in rows[:1536]))
    (dest/"inputs.json").write_text(json.dumps(rows)+"\n")


if __name__=="__main__":
    output=HERE.parent/"runs"/HERE.name
    output.mkdir(exist_ok=True,parents=True)
    if not (output/"start").exists():
        (output/"start").write_text(str(time.time()))
    store(make(),output)
