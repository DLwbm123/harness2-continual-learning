"""Locate dated mentions in the DATES text without reading the evaluation field."""
from datetime import date,datetime
import re

MONTH=r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
PATTERN=re.compile(r"\b(?:"+MONTH+r"\s+\d{1,2},\s+\d{4}|\d{4}-\d{2}-\d{2})\b",re.I)
PUBLICATION=re.compile(r"\beffective\s+(?:immediately\s+)?(?:on|upon|as of)\s+(?:the\s+)?(?:date\s+of\s+)?publication\b",re.I)

def iso(value):
    try:
        parsed=date.fromisoformat(value)
    except (TypeError,ValueError):
        return None
    return value if parsed.isoformat()==value else None

def options(text,published):
    out=[]
    for m in PATTERN.finditer(text):
        raw=m.group()
        value=iso(raw)
        if value is None:
            try:
                value=datetime.strptime(" ".join(raw.split()),"%B %d, %Y").date().isoformat()
            except ValueError:
                continue
        out.append(dict(number=len(out)+1,phrase=raw,offset=m.start(),date=value))
    pub=PUBLICATION.search(text)
    if pub:
        out.append(dict(number=len(out)+1,phrase=pub.group(),offset=pub.start(),date=published))
    return out
