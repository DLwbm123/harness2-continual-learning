"""Post-hoc diagnostics by observed history size and whether an old request was admitted."""
from case87 import HERE,ARMS,SEEDS,SCENES
from material87 import order,targets,DOMAIN
from collections import defaultdict,Counter
import json


def audit():
    data=map(json.loads,(HERE/"recorded"/"decisions.jsonl").read_text().splitlines())
    y=targets()
    tab=defaultdict(Counter)
    for k,scene in enumerate(SCENES):
        for seed in SEEDS:
            p,names,versions=order(y,seed,scene)
            stream=p["batches"]
            hist=defaultdict(list)
            for t,b in enumerate(stream):
                written=Counter()
                if scene=="pair" and t>=10:
                    for source in set(DOMAIN[y[j]] for j in b["ids"]):
                        assert hist[names.index(source)+1]
                for j in b["ids"]:
                    row=next(data)
                    while row[3]!=-1:
                        row=next(data)
                    assert row[:5]==[k,seed,t,-1,j]
                    outputs=row[5:5+len(ARMS)]
                    mask,_,_,owner,_=row[-5:]
                    written[owner]+=1
                    truth=y[j]
                    source=DOMAIN[truth]
                    primary=names[t]==source
                    def test(label):
                        return int(all(a[truth]==a[label] for a in versions[t:t+2]))
                    good={name:test(z) for name,z in zip(ARMS,outputs,strict=True)}
                    def add(key):
                        tab[key].update(n=1,**good,active=int(mask>=0),
                            lost=int(good["initial"]>good["union"]),gained=int(good["union"]>good["initial"]))
                        initial=outputs[ARMS.index("initial")]
                        revised=outputs[ARMS.index("union")]
                        tab[key].update(exact_lost=int(initial==truth!=revised),
                            foreign=int(initial==truth!=revised and DOMAIN[revised]!=source))
                    if scene=="overlap" and 0<t<10:
                        add("new" if primary else "old")
                    if scene=="pair" and t>=10:
                        room=names.index(source)+1
                        current=hist[room]
                        if t<20:
                            length="not_yet" if len(current)==1 else "minor_before" if current[1]<current[0]/2 else "major_before"
                            add(length)
                            add("2_main" if primary else "2_minority")
                        else:
                            add("third")
                        if mask>0 and mask&(1<<(room-1))==0:
                            add("excluded")
                for owner,count in written.items():
                    if owner:
                        hist[owner].append(count)
    assert next(data,None) is None
    return dict(tab)


if __name__=="__main__":
    print("group n active initial revised nearest shared harmed recovered exact_losses other_domain")
    for name,q in audit().items():
        print(name,q["n"],q["active"],*[round(q[k]*100/q["n"],2) for k in
             ("initial","union","nearest","shared")],q["lost"],q["gained"],q["exact_lost"],q["foreign"])
