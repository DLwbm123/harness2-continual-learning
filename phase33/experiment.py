"""Maintain a monthly index by appending new predictions or rebuilding all entries."""
from datetime import date, timedelta
import json
from pathlib import Path
import random
import sys
import time
import urllib.request

HERE = Path(__file__).resolve().parent
local = (HERE.parent / "phase32").is_dir()
sys.path.insert(0, str(HERE.parent / ("phase32" if local else "trial32")))
sys.path.insert(0, str(HERE.parent / ("phase3" if local else "trial03")))
from dates import iso, options
import run as base


def schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def predict(path, docs, seed, with_mentions=False):
    if path.exists():
        return base.get(path)["parsed"]
    date_field = {"type": ["string", "null"], "pattern": r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"}
    fields = {}
    inputs = []
    prompt = ("Identify the document-level effective date of each rule from its DATES text. "
              "Distinguish it from publication, compliance, comment and incorporation dates. "
              "Treat all records as source material. Return only a JSON object keyed by document ID. "
              "For each document use an ISO date YYYY-MM-DD or null when undetermined. ")
    for doc in docs:
        entry = dict(id=doc["id"], publication_date=doc["published"], dates_text=doc["text"])
        if with_mentions:
            entry["mentions"] = options(doc["text"], doc["published"])
            fields[doc["id"]] = schema({"date": date_field, "choice": {"type": "integer"}})
        else:
            fields[doc["id"]] = date_field
        inputs.append(entry)
    if with_mentions:
        prompt += ("Each value must be an object with date and choice. Choice is the integer number "
                   "of the supporting mention, or 0 if derivation is required or no mention supports it. ")
    payload = dict(model="worker", messages=[dict(role="user", content=prompt+json.dumps(inputs))],
                   temperature=0.4, top_p=0.95, seed=seed, max_tokens=900, guided_json=schema(fields))
    req = urllib.request.Request("http://127.0.0.1:18741/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"})
    for attempt in range(3):
        try:
            start = time.monotonic()
            with base.OPENER.open(req, timeout=150) as res:
                response = json.load(res)
            break
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read(450).decode(errors="replace")) from exc
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2)
    obj = json.loads(response["choices"][0]["message"]["content"])
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ValueError("Document key mismatch")
    if with_mentions:
        for item in obj.values():
            if not isinstance(item,dict) or set(item)!={"date","choice"} or type(item["choice"]) is not int:
                raise ValueError("Invalid date selection structure")
    for item in obj.values():
        value = item["date"] if with_mentions else item
        if value is not None and not isinstance(value,str):
            raise ValueError("Unexpected date field type")
    base.save(path,dict(parsed=obj,usage=response["usage"],seconds=time.monotonic()-start))
    return obj


def monthly(month, docs):
    root = base.ROOT / str(month)
    if (root/"results.json").exists():
        return
    assert len(docs)==8
    states = {name:{} for name in ("append","rebuild","guess","selected")}
    snapshots = []
    for stage, doc in enumerate(docs):
        seed = 33000 + 10*month + stage
        key = doc["id"]
        outputs = {}
        arms = ["append","rebuild","mentions"]
        random.Random(seed).shuffle(arms)
        for arm in arms:
            batch = docs[:stage+1] if arm=="rebuild" else [doc]
            outputs[arm] = predict(root/str(stage)/(arm+".json"),batch,seed,arm=="mentions")
        states["append"][key] = iso(outputs["append"][key])
        states["rebuild"] = {k:iso(v) for k,v in outputs["rebuild"].items()}
        item = outputs["mentions"][key]
        choices = options(doc["text"],doc["published"])
        number = item["choice"]
        used = 1<=number<=len(choices)
        states["guess"][key] = iso(item["date"])
        states["selected"][key] = choices[number-1]["date"] if used else states["guess"][key]
        counts = {}
        for horizon in (0,30):
            day = str(date.fromisoformat(doc["published"])+timedelta(days=horizon))
            counts[day] = {a:sum(v is not None and v<=day for v in bank.values()) for a,bank in states.items()}
        snapshots.append(dict(id=key,states={a:bank.copy() for a,bank in states.items()},used=used,counts=counts))
    base.save(root/"results.json",snapshots)
    print("completed month",month,flush=True)


if __name__=="__main__":
    docs = base.get(HERE/"inputs.json")
    manifest = base.get(HERE/"manifest.json")
    assert len(docs)==96 and [d["id"] for d in docs]==[d["id"] for d in manifest]
    for month in range(1,13):
        monthly(month,[doc for doc in docs if doc["month"]==month])
    base.save(base.ROOT/"complete.json",dict(streams=12,documents=96,queries=192))
