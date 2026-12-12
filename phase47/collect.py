"""Same training, disjoint 2025 supplemental panel, no scoring key in runtime."""
import json
from pathlib import Path
import sys
import time
import random
import signal
from collections import Counter
import importlib.util

ROOT=Path(__file__).resolve().parent.parent
spec=importlib.util.spec_from_file_location("archive43",ROOT/"phase43/collect.py")
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    start=out/"start"
    if not start.exists():
        start.write_text(str(time.time()))
    remaining=int(float(start.read_text())+21600-time.time()-60)
    assert remaining>=1
    signal.alarm(remaining)
    monthly=out/"monthly"
    monthly.mkdir(exist_ok=True)
    avoid=set()
    seen=set()
    for n in (32,33,41,43,45):
        avoid.update(r["id"] for r in json.loads((ROOT/f"phase{n}"/"manifest.json").read_text()))
    for n in (41,43,45):
        rows=json.loads((ROOT/"runs"/f"phase{n}"/"inputs.json").read_text())
        seen.update(x["text"].casefold() for x in rows)
    data=[r for r in rows if r["op"]!="test" and type(r["teacher"]) is bool]
    assert len(data)==3385 and max(x["date"] for x in data)<"2025"
    labels=[]
    for m in range(1,13):
        ym=202500+m
        save=monthly/f"{ym}.json"
        if not save.exists():
            time.sleep(.4)
            batch=ref.fetch(2025,m,"test")
            random.Random(470000+ym).shuffle(batch)
            fresh=[]
            unique=set()
            for r,k in batch:
                text=r["text"].casefold()
                if r["id"] in avoid or text in seen or text in unique:
                    continue
                unique.add(text)
                fresh.append((r,k))
                if len(fresh)==64:
                    break
            tmp=save.with_suffix(".tmp")
            tmp.write_text(json.dumps(fresh))
            tmp.replace(save)
        else:
            fresh=json.loads(save.read_text())
        for r,k in fresh:
            assert r["id"] not in avoid and r["teacher"] is None and r["text"].casefold() not in seen
            data.append(r)
            labels.append(k)
            seen.add(r["text"].casefold())
            avoid.add(r["id"])
        print(ym,len(fresh),flush=True)
    assert len(labels)>=400 and len({r["date"][:7] for r in data if r["op"]=="test"})>=8
    data.sort(key=lambda x:(x["date"],x["id"]))
    assert len(data)==len({r["id"] for r in data})
    manifest=[{k:r[k] for k in ("id","date","op")} for r in data]
    print("operations",Counter(x["op"] for x in data))
    for k,items in (("inputs",data),("labels",labels),("manifest",manifest)):
        (out/(k+".json")).write_text(json.dumps(items,indent=1,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
