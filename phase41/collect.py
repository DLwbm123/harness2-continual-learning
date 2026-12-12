"""Collect public summaries. Only document IDs, dates and splits belong in git."""
from pathlib import Path
import calendar
import html
import json
import random
import re
import signal
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError

URL="https://www.federalregister.gov/api/v1/documents.json"


def clean(s):
    return " ".join(html.unescape(re.sub("<[^>]+>"," ",s or "")).split())


def weak(action):
    final=bool(re.search(r"\bfinal rule\b",action,re.I))
    proposal=bool(re.search(r"\bproposed rule(?:making)?\b",action,re.I))
    return None if final==proposal else final


def get_month(year,month):
    ym=f"{year}-{month:02d}"
    options=[("conditions[type][]","RULE"),("conditions[type][]","PRORULE"),
             ("conditions[publication_date][gte]",ym+"-01"),
             ("conditions[publication_date][lte]",ym+f"-{calendar.monthrange(year,month)[1]}"),
             ("order","oldest"),("per_page","600")]
    options.extend(("fields[]",s) for s in ("document_number","publication_date","abstract","action","type"))
    entries={}
    page=1
    while True:
        request=Request(URL+"?"+urlencode(options+[("page",str(page))]),
                        headers={"User-Agent":"Public research data client/1.0"})
        for trial in range(4):
            try:
                with urlopen(request,timeout=35) as response:
                    obj=json.loads(response.read(12_000_001))
                break
            except (OSError,ValueError) as exc:
                if trial==3 or isinstance(exc,HTTPError) and exc.code in (400,401,403,404):
                    raise
                time.sleep(3*(trial+1))
        for raw in obj["results"]:
            assert raw["type"] in ("Rule","Proposed Rule")
            assert raw["publication_date"].startswith(ym)
            key=raw["document_number"]
            text=clean(raw["abstract"])
            if not 100<=len(text)<=1800 or "@" in text or not re.search("[A-Za-z]",text):
                continue
            entries[key]=dict(id=key,date=raw["publication_date"],text=text,teacher=weak(clean(raw["action"])),
                              label=(raw["type"]=="Rule"))
        if page>=obj["total_pages"]:
            break
        page+=1
    return [entries[k] for k in sorted(entries)]


def main(path):
    path.mkdir(parents=True,exist_ok=True)
    start=path/"start"
    if not start.exists():
        start.write_text(str(time.time()))
    remaining=int(float(start.read_text())+21600-time.time()-60)
    assert remaining>0
    signal.alarm(remaining)
    month_dir=path/"monthly"
    month_dir.mkdir(exist_ok=True)
    seen=set()
    labels,inputs,manifest=[],[],[]
    for year in range(2019,2024):
        for month in range(1,13):
            number=year*100+month
            save=month_dir/f"{number}.json"
            if not save.exists():
                time.sleep(.35)
                raw=get_month(year,month)
                rng=random.Random(410000+number)
                rng.shuffle(raw)
                selected=[]
                for e in raw:
                    if e["text"].casefold() in seen:
                        continue
                    selected.append(e)
                    seen.add(e["text"].casefold())
                    if len(selected)>=64:
                        break
                assert len(selected)>=16,(number,len(selected))
                tmp=save.with_suffix(".tmp")
                tmp.write_text(json.dumps(selected))
                tmp.replace(save)
            else:
                selected=json.loads(save.read_text())
                seen.update(e["text"].casefold() for e in selected)
            this=[]
            for i,e in enumerate(selected):
                role="future" if year>=2022 else ("audit" if i>=len(selected)-16 else "learn")
                this.append(dict(id=e["id"],date=e["date"],split=role,text=e["text"],
                                 teacher=e["teacher"] if role=="learn" else None))
                labels.append(dict(id=e["id"],label=e["label"]))
            for x in sorted(this,key=lambda x:(x["date"],x["id"])):
                inputs.append(x)
                manifest.append({k:x[k] for k in ("id","date","split")})
            print(number,len(selected),len(inputs),flush=True)
    assert len(seen)==len(inputs)==len({x["id"] for x in manifest})
    for name,items in (("labels",labels),("inputs",inputs),("manifest",manifest)):
        (path/(name+".json")).write_text(json.dumps(items,indent=1,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
