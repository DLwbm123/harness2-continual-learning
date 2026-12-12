"""Run once after freezing the programs. A worker receives only two shuffled lists of texts."""
from plan79 import HERE,ROOT,stage
import json
import random
import os
import sys
import time
sys.path.insert(0,str(stage(58)))
import prepare as bank
sys.path.insert(0,str(stage(69)))
import multidata as cl
from catalog import canonical


def split(raw,keys,banking):
    keep=[]
    dropped=dict(oos=0,previous=0,test_duplicate=0,empty=0)
    collected=set()
    for i,r in enumerate(raw):
        tag=r["label" if banking else "intent"]
        if not banking and tag==42:
            dropped["oos"]+=1
            continue
        label=tag if banking else tag-int(tag>42)
        text=r["text"]
        clean=canonical(text)
        if not clean:
            dropped["empty"]+=1
        elif clean in keys:
            dropped["previous"]+=1
        elif clean in collected:
            dropped["test_duplicate"]+=1
        else:
            collected.add(clean)
            keep.append((i,text,label))
    assert len(keep)+sum(dropped.values())==len(raw)
    random.Random(790).shuffle(keep)
    return [v[1] for v in keep],dict(n=len(keep),total=len(raw),dropped=dropped,rows=[[i,y] for i,t,y in keep])


def load(d,banking):
    import pyarrow.parquet as pq
    if banking:
        folder=ROOT/"runs"/"phase58"
        hist=bank.archive(folder)[0]
        test=d/"first.parquet"
        bank.download(test,"resolve/"+bank.PIN+"/data/test-00000-of-00001.parquet")
    else:
        folder=ROOT/"runs"/"phase69"
        hist=[]
        for name in ("train","validation"):
            p=folder/(name+".parquet")
            cl.request(p,"resolve/"+cl.PIN+"/plus/"+name+"-00000-of-00001.parquet")
            hist.extend(pq.read_table(p).to_pylist())
        test=d/"second.parquet"
        cl.request(test,"resolve/"+cl.PIN+"/plus/test-00000-of-00001.parquet")
    raw=pq.read_table(test).to_pylist()
    assert len(raw)==(3080 if banking else 5500) and len(hist)==(10003 if banking else 18350)
    clean,ref=split(raw,{canonical(r["text"]) for r in hist},banking)
    assert {y for i,y in ref["rows"]}==set(range(77 if banking else 150))
    return clean,ref


def main():
    d=ROOT/"runs"/HERE.name
    d.mkdir(parents=True,exist_ok=True)
    if not (d/"start").exists():
        (d/"start").write_text(str(time.time()))
    assert time.time()-float((d/"start").read_text())<8*3600-180
    if not os.environ.get("HTTPS_PROXY") or os.environ.get("NO_PROXY") or os.environ.get("no_proxy"):
        raise RuntimeError("Explicit proxy is required")
    inp={}
    refs={}
    for name in ("bank","clinc"):
        inp[name],refs[name]=load(d,name=="bank")
        print(name,refs[name]["n"],refs[name]["dropped"],flush=True)
    (d/"inputs.json").write_text(json.dumps(inp)+"\n")
    (d/"reference.json").write_text(json.dumps(refs)+"\n")


if __name__=="__main__":
    main()
