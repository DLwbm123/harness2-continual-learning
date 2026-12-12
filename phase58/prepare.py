"""Download only the exact public training partition and metadata via HTTPS."""
from pathlib import Path
from time import time
from urllib.request import Request,build_opener,HTTPRedirectHandler
from urllib.parse import urlparse
import ssl
import re
import json
import random
from collections import defaultdict,Counter
from catalog import canonical,plans,HERE,ROOT

PIN="1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
URL="https://huggingface.co/datasets/PolyAI/banking77/"


class SourceRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        u=urlparse(newurl)
        if u.scheme!="https" or not any(u.hostname==h or u.hostname.endswith("."+h)
                  for h in ("huggingface.co","hf.co")):
            raise ValueError("unexpected source host")
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def download(dest,path):
    if dest.is_file():
        return
    with build_opener(SourceRedirect()).open(Request(URL+path,headers={"User-Agent":"Research data client/1.0"}),timeout=45) as f:
        body=f.read(8_000_001)
        assert len(body)<8_000_001
    dest.write_bytes(body)


def archive(out):
    import pyarrow.parquet as pq
    download(out/"card.md","raw/"+PIN+"/README.md")
    download(out/"train.parquet","resolve/"+PIN+"/data/train-00000-of-00001.parquet")
    card=(out/"card.md").read_text()
    tags=re.findall(r"^ +'\d+': ([^\r\n]+)$",card,re.M)
    assert len(tags)==77
    data=pq.read_table(out/"train.parquet").to_pylist()
    assert len(data)==10003
    return data,tags


def split(data,n=12,seed=580):
    rng=random.Random(seed)
    seen=set()
    groups=defaultdict(list)
    for i,r in enumerate(data):
        key=canonical(r["text"])
        if key in seen or not key:
            continue
        groups[r["label"]].append(i)
        seen.add(key)
    train,test=[],[]
    for c in range(77):
        ids=groups[c]
        assert len(ids)>n
        rng.shuffle(ids)
        test.extend(ids[:n])
        train.extend(ids[n:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train,test


def prepare(out):
    raw,tags=archive(out)
    tr,dev=split(raw)
    ts=plans(580)
    stream=[[] for i in range(7)]
    for t in range(7):
        for i in tr[t*len(tr)//7:(t+1)*len(tr)//7]:
            r=raw[i]
            stream[t].append(dict(text=r["text"],receipt=ts[t][r["label"]]))
    test=[raw[i]["text"] for i in dev]
    print("unique",len(tr)+len(dev),"train",list(map(len,stream)),"hold",len(test),"max",max(map(len,(r["text"] for r in raw))))
    (out/"inputs.json").write_text(json.dumps(dict(terms=tags,train=stream,test=test,tables=ts[:-1]))+"\n")
    (out/"reference.json").write_text(json.dumps(dict(train=tr,test=dev,
                labels=[r["label"] for r in raw],tables=ts))+"\n")


if __name__=="__main__":
    folder=ROOT/"runs"/HERE.name
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"start").exists():
        (folder/"start").write_text(str(time()))
    prepare(folder)
