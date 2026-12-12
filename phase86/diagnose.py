"""Post-hoc decomposition on the matched training-stream arrivals. No decisions are changed."""
from plan86 import HERE,stage,SCENES,SEEDS,ARMS,PREVIOUS
from material import make,labels
from collections import Counter,defaultdict
import json


def breakdown():
    y=labels()
    it=map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines())
    prior=map(json.loads,(stage(84)/"recorded"/"decisions.jsonl").read_text().splitlines())
    output={}
    for k,w in enumerate(SCENES):
        examples={}
        times=defaultdict(Counter)
        routes=defaultdict(Counter)
        for s in SEEDS:
            plans,groups,cohort,maps=make(y,s,w)
            for t,b in enumerate(plans):
                left,right=maps[t:t+2]
                people={cohort[y[j]] for j in b["ids"]}
                for pos,i in enumerate(b["ids"],1):
                    row=next(it)
                    old=next(prior)
                    assert row[:4]==old[:4]==[k,s,t,i]
                    if t<7:
                        continue
                    p=dict(zip(ARMS,row[4:4+len(ARMS)],strict=True))
                    key,mass=row[-5:-3]
                    dominant,owner=old[5+len(PREVIOUS):7+len(PREVIOUS)]
                    role="frozen" if owner<0 else "shared" if owner==0 else "main" if owner==dominant else "other"
                    correct=left[y[i]],right[y[i]]
                    good={a:int((left[q],right[q])==correct) for a,q in p.items()}
                    minority=cohort[y[i]]!=groups[t]
                    n=max(0,key).bit_count()
                    segment=0 if pos<=8 else 1 if pos<=32 else 2 if pos<=128 else 3
                    members=[j+1 for j in range(max(0,key).bit_length()) if key&(1<<j)]
                    def update(table,field):
                        table[field].update(n=1,new=good["union"],prior=good["mixture"],base=good["frozen"],
                            single=good["old_local"],shared=good["shared"],mass=good["mass"],
                            recovered=int(good["union"]>good["mixture"]),damaged=int(good["union"]<good["mixture"]),
                            sizes=int(n==len(people)),frozen=int(key==-1),fallback=int(key==0),
                            distinct=int(p["mass"]!=p["union"]),address=int(mass!=key))
                    update(times,segment)
                    update(routes,role)
                    if minority:
                        update(times,segment+4)
                    if s==SEEDS[0]:
                        identifiers=dict(rescued=owner==0 and good["union"]>good["mixture"],
                                         minority=minority and good["union"]>max(good["mixture"],good["old_local"]),
                                         regressed=good["union"]<good["mixture"],
                                         two=minority and good["union"]>good["old_local"] and n>1)
                        for name,yes in identifiers.items():
                            if yes and name not in examples:
                                examples[name]=dict(index=i,batch=t+1,position=pos,target=y[i],
                                     correct=correct,owner=owner,rooms=members,
                                     predictions={a:[p[a],left[p[a]],right[p[a]]] for a in
                                                  ("frozen","old_local","mixture","union")})
        output[w]=dict(times=times,routes=routes,examples=examples)
    assert next(it,None) is None and next(prior,None) is None
    return output


if __name__=="__main__":
    print(json.dumps(breakdown(),indent=2))
