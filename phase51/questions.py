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
        "A deadline to send comments is recorded.",
        "The agency has listed a date when commenting closes.",
        "There is a specified final date for public input.",
        "The filing includes a public comments deadline.",
        "A closing day for comment submission is on record.",
        "A final day for written public feedback has been registered.",
        "The record contains a due date for comments from the public.",
        "An end date is present for the comment period."),
    "rule":(
        "The register lists the entry as Rule, excluding Proposed Rule.",
        "It is filed as a rule and proposals do not count.",
        "It belongs to the Rule classification, with proposed rules omitted.",
        "Its document type is Rule. Do not count proposed rules.",
        "The entry appears under Rules. Disregard items under Proposed Rules.",
        "This is a rule filing outside the proposed rule category.",
        "The record has the type Rule, as distinct from a proposal.",
        "Its category is the one for rules, excluding publications proposing rules."),
    "effective":(
        "An effective date appears in the record.",
        "There is a date for the action to take effect.",
        "A day is recorded on which the provisions become effective.",
        "A date is on file for the action to enter into force.",
        "The filing indicates when the measure becomes operative.",
        "A specific starting date for the measure has been registered.",
        "The record includes a day for the change to go into effect.",
        "It has a registered date of entry into effect.")
}


def requests(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r["batch"]].append(r)
    assert len(groups)>=75 and all(len(g)==4 for g in groups.values())
    rng=random.Random(510)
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
