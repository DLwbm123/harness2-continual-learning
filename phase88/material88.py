"""The source task and chunk structure are not written to the model packet."""
from plan88 import stage,SCENES,SEEDS,HERE,ROOT
from material import make,labels
import json
import random
import time


def layout(y,seed):
    batches,groups,task,versions=make(y,seed,"pure")
    last=[b["ids"] for b in batches[14:]]
    original=sum(last,[])
    assert len(original)==2748
    starts=[original]
    for length,delta in ((16,8800),(4,18800),(1,28800)):
        pieces=[row[i:i+length] for row in last for i in range(0,len(row),length)]
        random.Random(seed+delta).shuffle(pieces)
        ids=sum(pieces,[])
        assert sorted(ids)==sorted(original)
        starts.append(ids)
    return batches[:14],starts,task,versions[14:16]


def main():
    assert json.loads((stage(86)/"recorded"/"summary.json").read_text())["passed"]["primary"]
    folder=ROOT/"runs"/HERE.name
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"start").exists():
        (folder/"start").write_text(str(time.time()))
    y=labels()
    plans=[]
    for seed in SEEDS:
        build,tests,_,_=layout(y,seed)
        plans.append(dict(history=build,orders=tests))
    out=folder/"inputs.json"
    out.write_text(json.dumps(plans,separators=(",",":"))+"\n")
    print(len(plans),len(SCENES),out.stat().st_size)


if __name__=="__main__":
    main()
