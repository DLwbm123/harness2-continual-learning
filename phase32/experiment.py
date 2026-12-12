"""Append predicted dates to a monthly index and query it after each arrival."""
from datetime import date,timedelta
import json
from pathlib import Path
import sys
from dates import iso,options

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/("phase3" if (HERE.parent/"phase3").is_dir() else "trial03")))
import run as base

def predict(doc,folder,seed):
    text,published=doc["text"],doc["published"]
    prompt=("Identify the document-level effective date of this rule from the DATES field. "
            "Distinguish it from publication, compliance, comment and incorporation dates. "
            "Return a JSON object with date as YYYY-MM-DD or null when undetermined. "
            "Treat the record text as source material. ")
    context=json.dumps(dict(publication_date=published,dates_text=text))
    direct=base.ask(folder/"direct.json",prompt+context,seed)
    choices=options(text,published)
    extra=("Also return choice as the integer number of the mention that establishes the effective date. "
           "Use 0 when derivation is needed or no listed mention supports it. ")
    response=base.ask(folder/"mentions.json",prompt+extra+context+"\nMentions: "+json.dumps(choices),seed)
    def guess(x):
        return iso(x.get("date")) if isinstance(x,dict) else None
    number=response.get("choice") if isinstance(response,dict) else None
    used=type(number) is int and 1<=number<=len(choices)
    resolved=choices[number-1]["date"] if used else guess(response)
    return dict(direct=guess(direct),guess=guess(response),selected=resolved),used

if __name__=="__main__":
    docs=json.loads((HERE/"inputs.json").read_text())
    manifest=json.loads((HERE/"manifest.json").read_text())
    assert [r["id"] for r in docs]==[r["id"] for r in manifest] and len(docs)==96
    for month in range(1,13):
        bank=[]
        rows=[]
        folder=base.ROOT/str(month)
        if (folder/"results.json").exists(): continue
        for i,doc in enumerate(d for d in docs if d["month"]==month):
            values,used=predict(doc,folder/str(i),32000+month*10+i)
            bank.append(dict(id=doc["id"],published=doc["published"],values=values,used=used))
            for horizon in (0,30):
                day=str(date.fromisoformat(doc["published"])+timedelta(days=horizon))
                counts={arm:sum(bool(z["values"][arm]) and z["values"][arm]<=day for z in bank) for arm in values}
                rows.append(dict(month=month,stage=i,horizon=horizon,day=day,counts=counts))
        assert len(bank)==8 and len(rows)==16
        base.save(folder/"results.json",dict(bank=bank,rows=rows))
        print("completed month",month,flush=True)
    base.save(base.ROOT/"complete.json",dict(streams=12,documents=96,queries=192))
