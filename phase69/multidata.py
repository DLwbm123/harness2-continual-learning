"""Public domain membership, separate from the ordered service stream and the model.
Larson et al. (2019), CC BY 3.0. Field order excludes the original OOS entry.
"""
from collections import Counter
from pathlib import Path
import random
import json
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"phase58"))
from catalog import canonical
from prepare import SourceRedirect
from urllib.request import Request,build_opener

BASE="https://huggingface.co/datasets/clinc/clinc_oos/"
PIN="155b9c710419136e17307b80d0a13e68cd46b4ec"
# Re-indexed from https://github.com/clinc/oos-eval/blob/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/domains.json
# Departments: banking, credit cards, kitchen and dining, home, auto and commute,
# travel, utility, work, small talk, meta.
DOMAIN=list(map(int,"220466104239199834770382466019966680845451310243119532908653555735201004678384756863221901167768748772123397140258858395974837058941022416673409259759"))
assert len(DOMAIN)==150 and all(DOMAIN.count(n)==15 for n in range(10))


def request(where,relative):
    if where.is_file():
        return
    url=BASE+relative
    with build_opener(SourceRedirect()).open(Request(url,headers={"User-Agent":"Research data client/1.0"}),timeout=55) as fh:
        payload=fh.read(6000001)
    assert 3000<len(payload)<=6000000
    where.write_bytes(payload)


def schema(folder):
    f=folder/"metadata.md"
    request(f,"raw/"+PIN+"/README.md")
    meta=f.read_text().split("- config_name: plus",1)[1].split("- config_name: small",1)[0]
    fields=re.findall(r"^ +'(\d+)': ([^\r\n]+)$",meta,re.M)
    tags=[s.strip("'") for j,s in fields]
    assert [int(i) for i,s in fields]==list(range(151))
    assert len(set(tags))==151 and tags[42]=="oos"
    return [k for k in tags if k!="oos"]


def data(folder):
    import pyarrow.parquet as pq
    terms=schema(folder)
    seen=set()
    sources=[]
    labels={}
    summary={}
    for split,n,examples,ood,start in (("train",15250,100,250,0),("validation",3100,20,100,15250)):
        path=folder/(split+".parquet")
        request(path,"resolve/"+PIN+"/plus/"+split+"-00000-of-00001.parquet")
        items=pq.read_table(path).to_pylist()
        counts=Counter(row["intent"] for row in items)
        assert len(items)==n and counts[42]==ood
        assert all(counts[i]==examples for i in range(151) if i!=42)
        ids=[]
        for pos,row in enumerate(items,start):
            y=row["intent"]
            if y==42:
                continue
            clean=canonical(row["text"])
            if not clean or clean in seen:
                continue
            seen.add(clean)
            ids.append((pos,row["text"]))
            labels[pos]=y-int(y>42)
        summary[split]=dict(raw=n,oos=ood,duplicate=n-ood-len(ids),retained=len(ids))
        assert set(labels[i] for i,s in ids)==set(range(150))
        sources.append(ids)
    return terms,*sources,labels,summary
