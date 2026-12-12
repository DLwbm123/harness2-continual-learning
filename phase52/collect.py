"""Freeze monthly four-document requests without copying historical answer fields."""
from pathlib import Path
import sys
import time
import json
import signal
import importlib.util
import random

ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location("source43",ROOT/"phase43"/"collect.py")
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


def main(out):
    out.mkdir(exist_ok=True,parents=True)
    start=out/"start"
    if not start.exists():
        start.write_text(str(time.time()))
    limit=int(float(start.read_text())+21600-time.time()-60)
    assert limit>0
    signal.alarm(limit)
    monthly=out/"monthly"
    monthly.mkdir(exist_ok=True)
    avoid=set()
    seen=set()
    for n in (32,33,41,43,45,47,48,50,51):
        avoid.update(r["id"] for r in json.loads((ROOT/f"phase{n}"/"manifest.json").read_text()))
    for n in (41,43,45,47,48,50,51):
        rows=json.loads((ROOT/"runs"/f"phase{n}"/"inputs.json").read_text())
        seen.update(x["text"].casefold() for x in rows)
    source=json.loads((ROOT/"runs"/"phase47"/"inputs.json").read_text())
    source=[r for r in source if type(r["teacher"]) is bool and r["op"]!="test"]
    assert len(source)==3385 and all(r["date"]<"2025" for r in source)
    inputs=[]
    labels=[]
    for t in range(23):
        year,m=2025+t//12,1+t%12
        ym=year*100+m
        dest=monthly/f"{ym}.json"
        if dest.exists():
            chosen=json.loads(dest.read_text())
        else:
            time.sleep(.4)
            raw=ref.fetch(year,m,"test")
            random.Random(520000+ym).shuffle(raw)
            chosen=[]
            unique=set()
            for r,k in raw:
                text=r["text"].casefold()
                if r["id"] in avoid or text in seen or text in unique:
                    continue
                chosen.append((r,k))
                unique.add(text)
                if len(chosen)==32:
                    break
            chosen.sort(key=lambda p:(p[0]["date"],p[0]["id"]))
            chosen=chosen[:len(chosen)//4*4]
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(chosen))
            tmp.replace(dest)
        for i,(r,k) in enumerate(chosen):
            assert r["id"] not in avoid and r["text"].casefold() not in seen
            avoid.add(r["id"])
            seen.add(r["text"].casefold())
            inputs.append(dict(id=r["id"],date=r["date"],batch=f"{ym}-{i//4:02d}",text=r["text"]))
            labels.append(k)
        print(ym,len(chosen),flush=True)
    assert len(inputs)>=280 and len({r["date"][:7] for r in inputs})>=12 and len(inputs)%4==0
    manifest=[{k:r[k] for k in ("id","date","batch")} for r in inputs]
    for k,items in (("source",source),("inputs",inputs),("labels",labels),("manifest",manifest)):
        (out/(k+".json")).write_text(json.dumps(items,indent=1,ensure_ascii=False)+"\n")
    print("selected documents",len(inputs))


if __name__=="__main__":
    main(Path(sys.argv[1]))
