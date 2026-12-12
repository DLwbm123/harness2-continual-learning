"""Acquire only public fields. Scoring files stay separate until the predictor exits."""
from pathlib import Path
import sys
import time
import json
import random
import re
import signal
import calendar
import html
from collections import Counter
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError

ROOT=Path(__file__).resolve().parent.parent
URL="https://www.federalregister.gov/api/v1/documents.json"
STAMP=re.compile(r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2},?\s+\d{4}\b",re.I)


def clean(s):
    return " ".join(html.unescape(re.sub("<[^>]+>"," ",s or "")).split())


def proxy(dates,op):
    mentions=bool(re.search(r"\bcomments?\b",dates,re.I))
    effect=bool(re.search(r"\b(?:effective|takes? effect)\b",dates,re.I))
    if op=="test" or mentions==effect or not STAMP.search(dates):
        return None
    return mentions if op=="comment" else effect


def fetch(year,month,op):
    ym=f"{year}-{month:02d}"
    params=[("conditions[type][]","RULE"),("conditions[type][]","PRORULE"),
            ("conditions[publication_date][gte]",ym+"-01"),
            ("conditions[publication_date][lte]",ym+f"-{calendar.monthrange(year,month)[1]}"),
            ("order","oldest"),("per_page","600")]
    params.extend(("fields[]",x) for x in ("document_number","publication_date","abstract","dates",
                                          "comments_close_on","type","effective_on"))
    found={}
    page=1
    while True:
        req=Request(URL+"?"+urlencode(params+[("page",str(page))]),
                    headers={"User-Agent":"Public research data client/1.0"})
        for attempt in range(4):
            try:
                with urlopen(req,timeout=35) as reply:
                    obj=json.loads(reply.read(12_000_001))
                break
            except (OSError,ValueError) as e:
                if attempt==3 or isinstance(e,HTTPError) and e.code in (400,401,403,404):
                    raise
                time.sleep(3*(attempt+1))
        for r in obj["results"]:
            tag=r["document_number"]
            assert r["publication_date"].startswith(ym) and r["type"] in ("Rule","Proposed Rule")
            text=clean(r["abstract"])
            if not (100<=len(text)<=1800) or "@" in text or not re.search("[A-Za-z]",text):
                continue
            item=dict(id=tag,date=r["publication_date"],text=text,op=op,
                      teacher=proxy(clean(r["dates"]),op))
            key=dict(comment=bool(r["comments_close_on"]),rule=r["type"]=="Rule",effective=bool(r["effective_on"]))
            found[tag]=(item,dict(id=tag,**key))
        if page>=obj["total_pages"]:
            break
        page+=1
    return [found[k] for k in sorted(found)]


def main(out,old):
    out.mkdir(exist_ok=True,parents=True)
    start=out/"start"
    if not start.exists():
        start.write_text(str(time.time()))
    budget=int(float(start.read_text())+21600-time.time()-60)
    assert budget>0
    signal.alarm(budget)
    monthly=out/"monthly"
    monthly.mkdir(exist_ok=True)
    skip=set()
    for i in (32,33,41):
        skip.update(x["id"] for x in json.loads((ROOT/f"phase{i}"/"manifest.json").read_text()))
    prior=json.loads((old/"inputs.json").read_text())
    seen={r["text"].casefold() for r in prior}
    inputs=[dict(id=r["id"],date=r["date"],op="rule",text=r["text"],teacher=r["teacher"])
            for r in prior if r["split"]=="learn" and type(r["teacher"]) is bool]
    assert len(inputs)==1391
    labels=[]
    for year,op in ((2017,"comment"),(2018,"comment"),(2024,"effective"),(2025,"test")):
        for m in range(1,13):
            ym=year*100+m
            file=monthly/f"{ym}.json"
            if not file.exists():
                time.sleep(.4)
                records=fetch(year,m,op)
                random.Random(430000+ym).shuffle(records)
                batch=[]
                new=set()
                for r,k in records:
                    text=r["text"].casefold()
                    if r["id"] in skip or text in seen or text in new:
                        continue
                    batch.append((r,k))
                    new.add(text)
                    if len(batch)>=(96 if op=="test" else 64):
                        break
                assert len(batch)>=16,ym
                tmp=file.with_suffix(".tmp")
                tmp.write_text(json.dumps(batch))
                tmp.replace(file)
            else:
                batch=json.loads(file.read_text())
            for r,k in batch:
                assert r["text"].casefold() not in seen and r["id"] not in skip
                seen.add(r["text"].casefold())
                skip.add(r["id"])
                inputs.append(r)
                labels.append(k)
            print(ym,len(batch),flush=True)
    inputs.sort(key=lambda x:(x["date"],x["id"]))
    assert len(inputs)==len({r["id"] for r in inputs})
    manifest=[{k:r[k] for k in ("id","date","op")} for r in inputs]
    count=Counter(r["op"] for r in inputs if r["teacher"] is not None)
    assert set(count)=={"comment","rule","effective"} and min(count.values())>=200
    print("selected",Counter(r["op"] for r in inputs),"weak",count)
    for name,items in (("manifest",manifest),("inputs",inputs),("labels",labels)):
        (out/(name+".json")).write_text(json.dumps(items,indent=1,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
