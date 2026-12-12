"""Fetch a reproducible 12-month sample; keep raw text separate from labels."""
import calendar
import html
import json
from pathlib import Path
import random
import re
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from dates import iso,options

URL="https://www.federalregister.gov/api/v1/documents.json"

def fetch(params):
    req=Request(URL+"?"+urlencode(params),headers={"User-Agent":"Public research data client/1.0"})
    for attempt in range(3):
        try:
            with urlopen(req,timeout=35) as response:
                return json.load(response)
        except OSError:
            if attempt==2: raise
            time.sleep(2+attempt)

def main(out,year=2024,seed=932):
    docs,labels,manifest=[],[],[]
    for month in range(1,13):
        ym=f"{year}-{month:02d}"
        params=[("conditions[type][]","RULE"),("conditions[publication_date][gte]",ym+"-01"),
                ("conditions[publication_date][lte]",ym+f"-{calendar.monthrange(year,month)[1]}"),
                ("per_page","600"),("order","oldest")]
        params.extend(("fields[]",k) for k in ("document_number","publication_date","dates","effective_on","html_url"))
        items=[]
        page=1
        while True:
            obj=fetch(params+[("page",str(page))])
            items.extend(obj["results"])
            if page>=obj["total_pages"]: break
            page+=1
        bins=[[],[]]
        for r in items:
            text=" ".join(html.unescape(re.sub("<[^>]+>"," ",r["dates"] or "")).split())
            if not 0<len(text)<=2000 or not iso(r["effective_on"]) or not iso(r["publication_date"]): continue
            assert r["publication_date"].startswith(ym)
            choices=options(text,r["publication_date"])
            multiple=len({c["date"] for c in choices if not c["phrase"].lower().startswith("effective")})>=2
            bins[int(multiple)].append((r["document_number"],r["publication_date"],text,r["effective_on"],r["html_url"],multiple))
        rng=random.Random(seed+month)
        for group in bins:
            group.sort()
            rng.shuffle(group)
        chosen=bins[0][:4]+bins[1][:4]
        if len(chosen)<8: chosen+=(bins[0][4:]+bins[1][4:])[:8-len(chosen)]
        assert len(chosen)==8
        for key,pub,text,label,url,multiple in sorted(chosen,key=lambda x:(x[1],x[0])):
            docs.append(dict(id=key,month=month,published=pub,text=text))
            labels.append(dict(id=key,effective_on=label))
            manifest.append(dict(id=key,month=month,published=pub,url="https://www.federalregister.gov/d/"+key,multiple=multiple))
    assert len({d["id"] for d in docs})==96
    out.mkdir(exist_ok=True,parents=True)
    for name,data in (("inputs",docs),("labels",labels),("manifest",manifest)):
        (out/f"{name}.json").write_text(json.dumps(data,indent=2)+"\n")
    print("Frozen records",len(docs),"multi-date",sum(r["multiple"] for r in manifest))

if __name__=="__main__":
    main(Path(sys.argv[1]))
