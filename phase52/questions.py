"""Frozen menus and a strict, non-executing parser for one local model tool call."""
from collections import defaultdict
import re
import random

OPS=("comment","rule","effective")
ALIASES=("inspect_a","inspect_b","inspect_c")
SYSTEM=("Use exactly one listed tool with the user's batch identifier. It returns four booleans. "
        "After its response, count the true entries and reply with just one integer from 0 to 4.")
ASK={
"comment":(
    "The item has a public comment closing date on file.",
    "A deadline is listed for the receipt of comments.",
    "The record provides a day by which the public may submit comments.",
    "A last date for accepting feedback appears in the filing.",
    "A comments due date is part of the document record.",
    "The entry carries a date limiting how long public comments may be sent.",
    "The registry supplies a closing date for the public response period.",
    "There is a stated deadline for submitting written comments."),
"rule":(
    "The document is a Rule entry. Leave out proposed rules.",
    "It has been filed under Rule, with the proposed category excluded.",
    "It falls under the Rule type, as opposed to the Proposed Rule type.",
    "It appears in the category Rules. Proposals are excluded.",
    "The document class recorded is Rule. A proposed rule does not qualify.",
    "The record is classified as a rule and is outside the proposal category.",
    "This is a rule publication, excluding proposed rule publications.",
    "It is among rules on the register, with proposed rules omitted."),
"effective":(
    "The register specifies when the action becomes effective.",
    "An entry into force date has been provided for this filing.",
    "The item has a date of effect on the record.",
    "There is a registered date for these provisions to take effect.",
    "The document lists the day when it is to become effective.",
    "An effective date for this action has been entered.",
    "A date marking the start of the measure is stated.",
    "The record gives a calendar day for the measure to come into effect.")
}


def requests(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["batch"]].append(r)
    assert len(groups)>=70 and all(len(g)==4 for g in groups.values())
    rng=random.Random(520)
    forms={k:[i%len(ASK[k]) for i in range(len(groups))] for k in OPS}
    for values in forms.values():
        rng.shuffle(values)
    for i,(batch,g) in enumerate(groups.items()):
        names=dict(zip(OPS,rng.sample(ALIASES,3)))
        order={k:rng.sample(OPS,3) for k in OPS}
        for step in (1,2,3):
            for k in OPS[:step]:
                yield dict(batch=batch,ids=[r["id"] for r in g],month=g[0]["date"][:7],
                           code=f"B{i+1:04d}",stage=step,op=k,form=forms[k][i],
                           menu={names[a]:a for a in order[k] if a in OPS[:step]})


def messages(r):
    user=(f"Batch {r['code']}. How many of its four documents meet this condition? "+
          ASK[r["op"]][r["form"]])
    return [dict(role="system",content=SYSTEM),dict(role="user",content=user)]


def tools(r,questions):
    param=dict(type="object",properties=dict(batch=dict(type="string",description="Batch identifier.")),
               required=["batch"])
    return [dict(type="function",function=dict(name=name,description=questions[op],parameters=param))
            for name,op in r["menu"].items()]


def parse(r,raw):
    raw=raw.strip()
    if raw.count("<tool_call>")!=1 or raw.count("</tool_call>")!=1:
        return None
    prefix,body=raw.split("<tool_call>")
    if "<function=" in prefix or "<parameter=" in prefix:
        return None
    match=re.fullmatch(r"\s*<function=([A-Za-z0-9_]+)>\s*<parameter=batch>\s*([^<\s]+)"
                       r"\s*</parameter>\s*</function>\s*</tool_call>",body)
    if not match or match[1] not in r["menu"] or match[2]!=r["code"]:
        return None
    return r["menu"][match[1]]


def delivery(raw):
    if raw is not None and re.fullmatch("[0-4]",raw.strip()):
        return int(raw.strip())
    return None

def entry(r,questions):
    description=("Apply one registered operation to the four documents. Choose exactly one operation. "+
                 " ".join(name+": "+questions[k] for name,k in r["menu"].items()))
    param=dict(type="object",properties=dict(batch=dict(type="string",description="Batch identifier."),
        operation=dict(type="string",enum=list(r["menu"]),description="One operation alias.")),
        required=["batch","operation"])
    return [dict(type="function",function=dict(name="inspect_batch",description=description,parameters=param))]


def one(r,text):
    if text.count("<tool_call>")!=1 or text.count("</tool_call>")!=1:
        return None
    head,body=text.strip().split("<tool_call>")
    if "<function=" in head or "<parameter=" in head:
        return None
    pair=r"\s*<parameter=(batch|operation)>\s*([^<\s]+)\s*</parameter>"
    hit=re.fullmatch(r"\s*<function=inspect_batch>"+pair+pair+r"\s*</function>\s*</tool_call>",body)
    if not hit or hit[1]==hit[3]:
        return None
    args={hit[1]:hit[2],hit[3]:hit[4]}
    if args["batch"]!=r["code"]:
        return None
    return r["menu"].get(args["operation"])


def closed(text):
    return [dict(role="system",content="Count the true entries in the result of a completed operation. "
                 "Reply with just one integer from 0 to 4."),
            dict(role="user",content=text)]

VERSIONS=("flat","entry")
BASE=("flat","entry","isolated","bound")
CONTROL=("frozen","soft","shared","pool","active")
ARMS=BASE+CONTROL


def binding(name):
    assert name in ARMS
    mode="flat" if name in ("flat","isolated") else "entry"
    return mode,("installed" if name in BASE else name),name not in VERSIONS
