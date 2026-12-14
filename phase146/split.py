"""Select second-service segments without inspecting state values or action arguments."""
import json
import sys
import random
from collections import defaultdict
from pathlib import Path
import time
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/"runs"/"phase146"
sys.path.insert(0,str(BASE/"phase140"))
from select_rows import load,key,read,schema


def read_local(n,kind):
    return json.loads((OUT.parent/f"phase{n}"/(kind+".json")).read_text())


def available():
    a=load(134)
    learned={b[0]['spec'] for g in a['archives'] for b in g}
    specs,lookup=schema(read("schema"))
    blocked={(i,j) for n,kind in [(131,"train_ids")]+[(n,"local_ids") for n in (131,134,137,140,143)]
             for task in read_local(n,kind) for i,j,*_ in task}
    assert len(blocked)==1579
    d=load(71)
    seen={key(v) for b in d["batches"] for v in b["cases"]}|{key(v) for v in d["dev"]}
    for n in (114,120,123,125,128,131):
        seen.update(key(v) for g in load(n)["groups"] for b in g for v in b)
    seen.update(key(v) for g in a["fresh"] for b in g for v in b)
    for n in (137,140,143):
        seen.update(key(v) for b in load(n)["fresh"] for v in b)
    train={key(v) for g in load(131)["groups"] for b in g for v in b[:24]}
    pool=defaultdict(list)
    for i in range(1,128):
        for j,row in enumerate(read(f"dialogues_{i:03d}")):
            if (i,j) in blocked:
                continue
            turns=row["turns"]
            first=None
            previous=-1
            for t in range(1,len(turns),2):
                calls=[(f["service"],f["service_call"]["method"]) for f in turns[t]["frames"] if f.get("service_call")]
                if not calls:
                    continue
                if len(calls)!=1:
                    break
                name,operation=calls[0]
                if first is None:
                    first=name
                    prefix={"turns":[["",u["utterance"][:700]] for u in turns[:t:2]]}
                    if key(prefix) in train:
                        break
                if name==first:
                    previous=t
                    continue
                # Use service identifiers only to locate a contiguous first block.
                k=lookup.get((name,operation))
                ix=[h for h in range(0,t,2) if any(f["service"]==name for f in turns[h]["frames"])]
                if (k is not None and k not in learned and specs[k]["fields"] and 1<=len(ix)<=8
                        and ix[0]>previous and ix==list(range(ix[0],t,2))):
                    v={"spec":k,"turns":[[turns[h-1]["utterance"][:700],turns[h]["utterance"][:700]] for h in ix]}
                    if key(v) not in seen:
                        pool[k].append((i,j,ix[0],v))
                        seen.add(key(v))
                break
    return specs,pool

# Only used for evaluation. Do not supply these roles to the training compiler.
ROLE_PAIRS=(("from_location","to_location"),("origin","destination"),("departure_date","return_date"),
            ("check_in_date","check_out_date"),("pickup_date","dropoff_date"))


def relations(spec):
    names=[f[0] for f in spec["fields"]]
    return [(names.index(x),names.index(y)) for x,y in ROLE_PAIRS if x in names and y in names]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    if not (OUT/"start").exists():
        (OUT/"start").write_text(str(time.time()))
    specs,pool=available()
    ids=sorted(k for k,v in pool.items() if relations(specs[k]) and len(v)>=22)
    assert ids==[3,4,5,18,19,26,37,38,39,40]
    tasks=[random.Random(146000+k).sample(pool[k],22) for k in ids]
    locs=[[[i,j,k,first] for i,j,first,_ in task] for k,task in zip(ids,tasks)]
    cases=[[v for _,_,_,v in task] for task in tasks]
    assert len({(i,j) for b in locs for i,j,_,_ in b})==220
    blind=read_local(143,"blind")
    data=dict(tasks=blind["tasks"],train=blind["train"],exam={k:specs[k] for k in ids},cases=cases)
    for name,item in (("inputs",data),("local_ids",locs)):
        (OUT/(name+".json")).write_text(json.dumps(item,separators=(",",":"))+"\n")
    print("test segments",len(ids)*22,"turns",sum(len(v["turns"]) for b in cases for v in b))


if __name__=="__main__":
    main()
