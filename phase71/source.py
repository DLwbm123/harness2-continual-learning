"""Prepare only the training split. Keep cache, text and evaluation records out of Git."""
import gzip
import os
import random
import subprocess
import re
import json
import time
import concurrent.futures
from collections import defaultdict,Counter
from layout import HERE,ROOT

REVISION="e852981ae34990f4358979625854259302feaa78"
BASE="https://raw.githubusercontent.com/google-research-datasets/dstc8-schema-guided-dialogue/"
DEST=ROOT/"runs"/HERE.name


def get(rel,cache,deadline):
    dst=cache/(rel+".gz")
    if not dst.exists():
        proxy=os.environ.get("HTTPS_PROXY","")
        if not proxy or os.environ.get("NO_PROXY","") or os.environ.get("no_proxy",""):
            raise RuntimeError("Explicit proxy required. Do not bypass it.")
        if time.time()+200>deadline or sum(x.stat().st_size for x in cache.glob("*.gz"))>515_000_000:
            raise RuntimeError("acquisition limit")
        r=subprocess.run(["curl","-qfsSL","--proxy",proxy,"--max-time","50","--retry","2","--config","-"],
                         input=('url = "'+BASE+REVISION+"/train/"+rel+'"\n').encode(),
                         capture_output=True,timeout=180)
        if r.returncode:
            raise RuntimeError((rel,r.returncode,r.stderr[:140]))
        data=json.loads(r.stdout)
        part=dst.with_suffix(".part")
        with gzip.open(part,"wb",compresslevel=3) as z:
            z.write(r.stdout)
        part.replace(dst)
        return data
    with gzip.open(dst,"rt") as f:
        return json.load(f)


def schema(data):
    index={}
    items=[]
    for s in data:
        fields={r["name"]:r["description"] for r in s["slots"]}
        for q in s["intents"]:
            index[(s["service_name"],q["name"])]=len(items)
            items.append(dict(service=s["service_name"],service_desc=s["description"],
                         intent=q["name"],description=q["description"],
                         fields=[[k,fields[k]] for k in q["required_slots"]]))
    return items,index


def normalize(s):
    return re.sub(r"[\W_]+"," ",s.casefold()).strip()


def first(record,specs,index):
    turns=record["turns"]
    if not turns or len(turns[0]["frames"])!=1 or turns[0]["speaker"]!="USER":
        return "first"
    head=turns[0]["frames"][0]
    name=head["service"]
    key=(name,head["state"]["active_intent"])
    if key not in index or not specs[index[key]]["fields"]:
        return "schema"
    slots=[p[0] for p in specs[index[key]]["fields"]]
    last=[0]*len(slots)
    prepared=[]
    truth=[]
    digest=[]
    preceding=""
    for t in range(1,9):
        if 2*t>len(turns):
            return "no_call"
        user,assistant=turns[2*t-2:2*t]
        if user["speaker"]!="USER" or assistant["speaker"]!="SYSTEM":
            return "turn"
        task=[f for f in user["frames"] if f["service"]==name]
        if len(task)!=1 or task[0]["state"]["active_intent"]!=key[1]:
            return "changed_intent"
        held=task[0]["state"]["slot_values"]
        truth.append(sum((1<<j) for j,k in enumerate(slots) if held.get(k)))
        prepared.append([preceding[:700],user["utterance"][:700]])
        digest.append(normalize(user["utterance"]))
        for frame in assistant["frames"]:
            if frame["service"]==name:
                for a in frame["actions"]:
                    if a["act"]=="REQUEST" and a.get("slot") in slots:
                        last[slots.index(a["slot"])]=t
        calls=[(r["service"],r["service_call"]) for r in assistant["frames"] if r.get("service_call")]
        if calls:
            if len(calls)!=1 or (calls[0][0],calls[0][1]["method"])!=key:
                return "different_call"
            if not set(slots)<=set(calls[0][1]["parameters"]):
                return "incomplete"
            return dict(digest=tuple(digest),name=name,turns=prepared,spec=index[key],truth=truth,last=last)
        preceding=assistant["utterance"]
        digest.append(normalize(preceding))
    return "too_long"


def split(books):
    chosen=[]
    held=[]
    by_service=[]
    rng=random.Random(710)
    for name in sorted(books):
        rows=books[name]
        rng.shuffle(rows)
        n=len(rows)//4 if len(rows)<80 else 40
        held.extend(rows[:n])
        chosen.extend(rows[n:n+240])
        by_service.append([len(rows),len(rows[n:n+240]),n])
    random.Random(711).shuffle(chosen)
    return chosen,held,by_service


def make(source,dest=DEST):
    dest.mkdir(parents=True,exist_ok=True)
    packs,lookup=schema(source("schema.json"))
    seen=set()
    counts=Counter()
    books=defaultdict(list)
    k=0
    for i in range(1,128):
        for record in source(f"dialogues_{i:03d}.json"):
            r=first(record,packs,lookup)
            if type(r)==str:
                counts[r]+=1
            elif r["digest"] in seen:
                counts["duplicate"]+=1
            else:
                seen.add(r["digest"])
                counts["eligible"]+=1
                r["index"]=k
                books[r["name"]].append(r)
            k+=1
    train,dev,service=split(books)
    n=len(train)
    unique={r["digest"][0] for r in train}
    def visible(r):
        return dict(spec=r["spec"],turns=r["turns"])
    def record(r):
        return dict(index=r["index"],service=sorted(books).index(r["name"]),
                    fresh=r["digest"][0] not in unique,n=len(r["last"]),
                    truth=r["truth"],last=r["last"])
    inputs=dict(specs=packs,dev=[visible(r) for r in dev],batches=[])
    for t in range(7):
        part=train[t*n//7:(t+1)*n//7]
        inputs["batches"].append(dict(cases=[visible(r) for r in part],receipts=[r["last"] for r in part]))
    ref=dict(rows=[record(r) for r in train+dev],
             summary=dict(n=k,filtered=dict(counts),service=service,n_train=n,n_dev=len(dev),
                         fresh=sum(r["digest"][0] not in unique for r in dev)))
    assert n+len(dev)==len({r["index"] for r in ref["rows"]}) and len(books)>=2
    for name,data in (("inputs",inputs),("reference",ref)):
        (dest/(name+".json")).write_text(json.dumps(data,separators=(",",":"))+"\n")
    print(ref["summary"])
    for collection in (train,dev):
        print("cases",len(collection),"fields",sum(len(r["last"]) for r in collection),
              "decisions",sum(len(r["last"])*len(r["turns"]) for r in collection))
    print("input bytes",(dest/"inputs.json").stat().st_size)


def main():
    cache=DEST/"train"
    cache.mkdir(parents=True,exist_ok=True)
    if not (DEST/"start").exists():
        (DEST/"start").write_text(str(time.time()))
    stop=float((DEST/"start").read_text())+8*3600
    def fetch(i):
        get(f"dialogues_{i:03d}.json",cache,stop)
        if i%16==0:
            print("files through group",i,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,range(1,128)))
    make(lambda f:get(f,cache,stop))


if __name__=="__main__":
    main()
