"""The fine labels stay on this side. Do not transfer the reference or the source files."""
from multidata import data,DOMAIN,ROOT,HERE
import random
import json
import time


def revisions(seed=690):
    rng=random.Random(seed)
    groups=[[i for i,g in enumerate(DOMAIN) if g==a] for a in range(10)]
    out=[DOMAIN.copy()]
    for _ in range(7):
        order=list(range(10))
        rng.shuffle(order)
        step=rng.randint(1,9)
        for row in groups:
            rng.shuffle(row)
        updated=[r[:7] for r in groups]
        for i,q in enumerate(order):
            updated[order[(i+step)%10]].extend(groups[q][7:])
        groups=updated
        table=[None]*150
        for a,row in enumerate(groups):
            assert len(row)==15
            for u in row:
                table[u]=a
        assert all(v is not None for v in table) and sum(i!=j for i,j in zip(table,out[-1]))==80
        out.append(table)
    return out


def main():
    out=ROOT/"runs"/HERE.name
    out.mkdir(exist_ok=True,parents=True)
    if not (out/"start").exists():
        (out/"start").write_text(str(time.time()))
    terms,train,test,labels,summary=data(out)
    random.Random(690).shuffle(train)
    plans=revisions()
    n=len(train)
    blocks=[]
    for t in range(7):
        ids=train[n*t//7:n*(t+1)//7]
        blocks.append([dict(text=text,domain=DOMAIN[labels[i]],moving=plans[t][labels[i]]) for i,text in ids])
    print("distribution",summary,list(map(len,blocks)))
    packet=dict(terms=terms,train=blocks,test=[s for i,s in test],tables=plans[:-1])
    (out/"inputs.json").write_text(json.dumps(packet)+"\n")
    (out/"reference.json").write_text(json.dumps(dict(train=[i for i,s in train],test=[i for i,s in test],
                                                 labels=labels,summary=summary))+"\n")


if __name__=="__main__":
    main()
