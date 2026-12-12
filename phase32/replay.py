"""Post-hoc interface audit of the first JSON object returned by each frozen call."""
from datetime import date, timedelta
import json
from pathlib import Path
import re
import sys

from dates import iso, options

DATE_KEYS = ("date", "effective_date", "document_effective_date", "document_level_effective_date", "document_date")


def parse(path):
    reply = json.loads(path.read_text())["reply"]
    text = re.sub(r"^\s*```(?:json)?\s*", "", reply).lstrip()
    obj, _ = json.JSONDecoder().raw_decode(text)
    keys = [k for k in DATE_KEYS if k in obj]
    if len(keys) != 1:
        raise ValueError("Expected one date field")
    return iso(obj[keys[0]]), obj.get("choice")


def main(src, dst, inputs):
    docs = json.loads(inputs.read_text())
    for month in range(1, 13):
        bank, rows = [], []
        for i, doc in enumerate(d for d in docs if d["month"] == month):
            folder = src / str(month) / str(i)
            direct, _ = parse(folder / "direct.json")
            guess, number = parse(folder / "mentions.json")
            choices = options(doc["text"], doc["published"])
            used = type(number) is int and 1 <= number <= len(choices)
            selected = choices[number - 1]["date"] if used else guess
            values = dict(direct=direct, guess=guess, selected=selected)
            bank.append(dict(id=doc["id"], published=doc["published"], values=values, used=used))
            for horizon in (0, 30):
                day = str(date.fromisoformat(doc["published"]) + timedelta(days=horizon))
                counts = {arm: sum(bool(z["values"][arm]) and z["values"][arm] <= day for z in bank)
                          for arm in values}
                rows.append(dict(month=month, stage=i, horizon=horizon, day=day, counts=counts))
        dest = dst / str(month)
        dest.mkdir(exist_ok=True, parents=True)
        (dest / "results.json").write_text(json.dumps(dict(bank=bank, rows=rows)))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
