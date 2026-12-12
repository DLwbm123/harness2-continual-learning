"""Descriptive diagnostics. The registered decision always uses the original stratified draws."""
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent


def read(root,name):
    with gzip.open(root/(name+".jsonl.gz"),"rt") as f:
        return list(map(json.loads,f))


def analyze(rows,primary,ref):
    streams=defaultdict(int)
    counts=defaultdict(int)
    by_style=defaultdict(lambda:[0,0])
    for r in rows:
        key=r["domain"],r["index"]
        effect=int(r["ok"][primary])-int(r["ok"][ref])
        streams[key]+=effect
        counts[key]+=1
        by_style[r["form"]][0]+=effect
        by_style[r["form"]][1]+=1
    assert len(set(counts.values()))==1
    n=next(iter(counts.values()))
    values=list(streams.values())
    rng=random.Random(4244)
    boot=sorted(sum(rng.choices(values,k=len(values)))/len(rows) for _ in range(4000))
    leave_out={str(k):(sum(values)-v)/(len(rows)-m) for k,(v,m) in by_style.items()}
    assert sum(values)==sum(s[0] for s in by_style.values())
    return dict(streams=len(streams),per_stream=n,
                won=sum(v>0 for v in values),tied=sum(v==0 for v in values),lost=sum(v<0 for v in values),
                unstratified=[sum(values)/len(rows),boot[99],boot[3899]],omit_style=leave_out)


def examples(records,bindings):
    result={}
    for i,b in enumerate(bindings):
        x=records[2*i:2*i+2]
        assert all((r["domain"],r["index"],r["cycle"],r["step"],r["site"])==(
            b["domain"],b["index"],b["cycle"],b["step"],b["target"]) for r in x)
        if x[0]["kind"]!="stable" or x[0]["form"]<7:
            continue
        if all(r["changed"] and r["ok"]["filter"] and not r["ok"]["recent"] for r in x):
            kind="corrected"
        elif all(not r["changed"] and r["ok"]["recent"] and not r["ok"]["filter"] for r in x):
            kind="damaged"
        else:
            continue
        if kind not in result:
            result[kind]=dict(domain=b["domain"],index=b["index"],cycle=b["cycle"],seen=b["step"]+1,
                              site=b["target"],filter=b["decisions"]["filter"],recent=b["decisions"]["recent"],
                              stages=[r["stage"] for r in x])
    return result


def main():
    root=ROOT/"phase42"/"recorded"
    records=read(root,"queries")
    out={"primary":analyze(records,"filter","recent"),
         "examples":examples(records,read(root,"bindings"))}
    other=ROOT/"phase44"/"recorded"
    if (other/"summary.json").is_file():
        pairs=read(other,"queries")
        out["replication"]=analyze([r for r in pairs if r["side"]=="repeat"],"filter","recent")
        out["shift_transfer"]=analyze([r for r in pairs if r["side"]=="shift"],"adapt","filter")
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
