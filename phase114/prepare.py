"""Select offline dialogues without testing parameter values, user state or REQUEST.
The scorer opens annotated frames separately once all prediction files are sealed.
"""
from pathlib import Path
from collections import defaultdict
import gzip
import json
import random
import re
import time
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/"runs"/HERE.name
OLD = ROOT/"runs"/"phase71"
sys.path.insert(0, str(ROOT/"phase71"))
from source import normalize, schema


def read(name):
    with gzip.open(OLD/"train"/(name+".json.gz"),"rt") as f:
        return json.load(f)


def key(turns):
    return tuple(normalize(z) for pair in turns for z in pair)


def visible(row, specs, lookup):
    dialog = row["turns"]
    seq = []
    prev = ""
    for i in range(0, min(16,len(dialog)-1), 2):
        u,s = dialog[i:i+2]
        if u["speaker"]!="USER" or s["speaker"]!="SYSTEM":
            return
        seq.append([prev[:700],u["utterance"][:700]])
        prev = s["utterance"]
        calls = [(f["service"],f["service_call"]["method"])
                 for f in s["frames"] if f.get("service_call")]
        if calls:
            if len(calls)==1 and calls[0] in lookup:
                j=lookup[calls[0]]
                if specs[j]["fields"]:
                    return {"spec":j,"turns":seq}
            return


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    stamp=OUT/"start"
    if not stamp.exists():
        stamp.write_text(str(time.time()))
    past=json.loads((OLD/"inputs.json").read_text())
    excluded={key(c["turns"]) for b in past["batches"] for c in b["cases"]}
    excluded.update(key(c["turns"]) for c in past["dev"])
    specs,lookup=schema(read("schema"))
    available=defaultdict(list)
    seen=set(excluded)
    for i in range(1,128):
        for j,r in enumerate(read(f"dialogues_{i:03d}")):
            v=visible(r,specs,lookup)
            if v is None:continue
            k=key(v["turns"])
            if k in seen:continue
            seen.add(k)
            available[specs[v["spec"]]["service"]].append((i,j,v))
    domains=defaultdict(list)
    for name,rows in sorted(available.items()):
        if len(rows)>=96:
            domains[re.sub(r"_\d+$","",name)].append(name)
        random.Random("114-"+name).shuffle(rows)
    names=[max(v,key=lambda n:len(available[n])) for _,v in sorted(domains.items())]
    ids=[]
    groups=[]
    splits=[]
    for r in range(2):
        group=[]
        for name in names:
            data=available[name][96*r:96*(1+r)]
            if len(data)<96:continue
            group.append([v for i,j,v in data])
            ids.append([[i,j,v["spec"],len(v["turns"])] for i,j,v in data[48:]])
            splits.append([r,name,len(available[name]),sum(len(v["turns"])>1 for i,j,v in data)])
        groups.append(group)
    assert len(groups[0])>=6 and len(groups[1])>=4
    digests=[key(c["turns"]) for g in groups for rows in g for c in rows]
    assert len(set(digests))==len(digests) and not excluded.intersection(digests)
    widths=[len(specs[c["spec"]]["fields"])*len(c["turns"]) for g in groups for rows in g for c in rows]
    print(splits)
    print("tasks",list(map(len,groups)),"dialogs",len(digests),"decisions",sum(widths))
    for name,obj in (("inputs",dict(specs=specs,groups=groups)),("local_ids",ids),("split",splits)):
        (OUT/(name+".json")).write_text(json.dumps(obj,separators=(",",":"))+"\n")


if __name__=="__main__":
    prepare()
