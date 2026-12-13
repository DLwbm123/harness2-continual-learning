from plan91 import ROOT,HERE,SEEDS,N
from material87 import order,targets
import json
import time


def main():
    assert not (ROOT/"runs"/"phase79"/"start").exists()
    import os
    if "SERIES_DEADLINE" in os.environ:
        assert int(os.environ["SERIES_DEADLINE"])-time.time()>=15300
    dest=ROOT/"runs"/HERE.name
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/"start").exists():
        (dest/"start").write_text(str(time.time()))
    d=json.loads((ROOT/"runs"/"phase69"/"inputs.json").read_text())
    words=[q["text"] for b in d["train"] for q in b]
    assert len(words)==N and all(type(v)==str for v in words)
    y=targets()
    flows=[order(y,s,"pair")[0]["batches"] for s in SEEDS]
    p=dest/"inputs.json"
    p.write_text(json.dumps(dict(terms=d["terms"],words=words,flows=flows),separators=(",",":"))+"\n")
    print(N,len(flows),p.stat().st_size)


if __name__=="__main__":
    main()
