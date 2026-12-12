from random import Random
from normalize import HERE,view,combine,LETTERS,read
from material import Example,reference,phrase,STATES,DOMAINS
from collections import Counter
import json
import time

# Each predicate describes the cells receiving the special action.
FRAMES=(
    "If {p}, {d} the entry. If not, {n} it.",
    "Default: {n}. Exception: {p}. For that exception, {d}.",
    "Always {d} if and only if {p}; {n} in all other cases.",
    "The standard treatment is to {n}. Where {p}, staff must instead {d}.",
    "Instruction for this period: {d} whenever {p}. For the rest, {n}.",
    "Start with a decision to {n}. Replace that decision with {d} if {p}.",
    "Records for which {p} are in the group to {d}. Put all others in the group to {n}.",
    "In general, {n} each record. There is a single deviation: if {p}, {d}.",
    "Apply this test: {p}. Success means {d}, failure means {n}.",
    "Normally the clerk will {n}, but the clerk will {d} in precisely this situation: {p}.",
    "To {d} the record, require that {p}. Where this does not hold, {n}.",
    "Whenever the following criterion fails, {n}. Whenever it holds, {d}. Criterion: {p}.",
    "We {d} solely under the following condition: {p}. We {n} the other entries.",
    "The general instruction is {n}, superseded by {d} for entries satisfying this test: {p}.",
    "Decision sheet. {p}. If that statement is true, {d}. Otherwise, {n}.",
    "Unless {p}, {n} the record. If the exception holds, {d} instead.",
    "First check whether {p}. If so, our decision is {d}. In all remaining circumstances it is {n}.",
    "Staff should {n} by default, and only {d} when {p}.",
    "Use the following criterion to {d}: {p}. A failed check means {n}.",
    "We {n} every submission outside the following group: {p}. For the group itself we {d}."
)


def sentence(d,s,t,a,k):
    ss=DOMAINS[d][2][s]
    tt=DOMAINS[d][3][t]
    if k<4:
        return phrase(ss,tt,k,a)
    p=(
        (f"status is {ss} while tag is not {tt}",f"status is {ss} and tag is {tt}",
         f"at least one holds: status {ss}, tag {tt}",f"exactly one holds: status {ss}, tag {tt}"),
        (f"it has {ss} status but lacks the {tt} tag",f"both the {tt} tag and {ss} status are present",
         f"it has {ss} status or a {tt} tag, including cases with both",
         f"it has {ss} status or a {tt} tag, excluding cases with both"),
        (f"the status matches {ss} and the tag differs from {tt}",
         f"the tag matches {tt} and the status matches {ss}",
         f"the status matches {ss} or the tag matches {tt} or both",
         f"just one match occurs between status and {ss} and between tag and {tt}"),
        (f"there is a {ss} status with no {tt} tag",f"there is a {tt} tag alongside {ss} status",
         f"the tag is {tt}, the status is {ss}, or both are true",
         f"the tag is {tt} or the status is {ss}, but never both")
    )[(k-4)%4 if k<8 else ((k-8)//2+(k%2))%4][a%4]
    action,other=("include","exclude") if a<4 else ("exclude","include")
    return FRAMES[k-4].format(d=action,n=other,p=p)


def make57():
    rng=Random(570)
    for train in (True,False):
        for d in range(3):
            tasks=[(k,c,a) for k in (range(8) if train else range(8,24))
                   for c in range(8 if train else 4) for a in range(8)]
            rng.shuffle(tasks)
            for i,(k,c,a) in enumerate(tasks):
                name=f"{'A' if train else 'B'}{d}{i:04d}"
                site="Office-"+name
                s,t,other=rng.randrange(2),rng.randrange(3),rng.randrange(8)
                e,f,order=rng.randrange(3),rng.randrange(3),rng.randrange(2)
                for v in range(1 if train else 2):
                    x=2 if v and c==0 else s
                    val=a
                    if v and c==1:
                        val=a//4*4+(a+rng.randint(1,3))%4
                    if v and c==2:
                        val=a^4
                    b=other^4 if v and c==3 else other
                    lines=[site+": "+sentence(d,x,t,val,k),
                           "Center-"+name+": "+sentence(d,e,f,b,k)]
                    if order:
                        lines.reverse()
                    row=dict(id=name,site=site,d=d,notice="\n".join(lines))
                    if train:
                        row["obs"]=[[u,w,reference(val,x,t,u,w)] for u,w in rng.sample(STATES,2)]
                    yield Example(row,val,x,t,k,"history" if train else
                                  ("binding","operator","polarity","scope")[c]).verify()


if __name__=="__main__":
    dest=HERE.parent/"runs"/HERE.name
    dest.mkdir(exist_ok=True,parents=True)
    if not (dest/"start").exists():
        (dest/"start").write_text(str(time.time()))
    rows=[x.row for x in make57()]
    assert len(rows)==4608
    for b in (False,True):
        t,f,m=zip(*(view(r,b) for r in rows[:1536]))
        assert not set(t)&{view(r,b)[0] for r in rows[1536:]}
        print(len(set(t)),sum(f),Counter(sum(a) for a in combine(t,m)))
    (dest/"inputs.json").write_text(json.dumps(rows)+"\n")
