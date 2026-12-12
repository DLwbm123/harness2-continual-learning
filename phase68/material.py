"""Create the experiments from the original split on the scoring machine only."""
from scheme import HERE,ROOT,SEEDS,sequence
from time import time
import json
import sys
sys.path.insert(0,str(ROOT/"phase58"))
from catalog import plans


def main():
    src=ROOT/"runs"/"phase58"
    out=ROOT/"runs"/HERE.name
    out.mkdir(parents=True,exist_ok=True)
    if not (out/"start").exists():
        (out/"start").write_text(str(time()))
    ref=json.loads((src/"reference.json").read_text())
    original=json.loads((src/"inputs.json").read_text())
    labels=[ref["labels"][i] for i in ref["train"]]
    data={k:original[k] for k in ("test","terms")}
    data["streams"]=[]
    for seed in SEEDS:
        blocks=sequence(seed)
        tables=plans(seed)[:-1]
        data["streams"].append([dict(table=table,queue=[table[labels[i]] for i in ids])
                           for table,ids in zip(tables,blocks,strict=True)])
    f=out/"inputs.json"
    f.write_text(json.dumps(data)+"\n")
    print(len(data["streams"]),len(labels),len(data["test"]),f.stat().st_size)


if __name__=="__main__":
    main()
