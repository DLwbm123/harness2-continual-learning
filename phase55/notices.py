"""Published synthetic notices. Gold slots are never passed to the rewriter or judge."""
from pathlib import Path
import sys
from collections import defaultdict
from dataclasses import replace
import re

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/("phase54" if (ROOT/"phase54").is_dir() else "trial54")))
from panel import folder,mark
from stream import DOMAINS,evaluation

def style(r):
    return int(r.site.split("-")[-1])//2%4


def records(seed=550,n=64,key="V"):
    return [mark(r,key) for r in evaluation(seed,n)]


def slots(r,v):
    _,_,states,tags=DOMAINS[r.domain]
    direction="include" if r.include else "exclude"
    a=(r.site,states[(r.old,r.new)[v]],tags[r.exempt],direction)
    b=(r.other,states[r.side],tags[(r.exempt+1)%3],direction)
    return [b,a] if r.order else [a,b]


def reverse(d):
    return {"include":"exclude","exclude":"include"}[d]


def render(parts,k):
    def line(t):
        s,x,g,d=t
        n=reverse(d)
        if k==0:
            return f"{s} (current): normally {n}. The sole group to {d} consists of {x} entries without the {g} tag."
        if k==1:
            return f"For {s}, {x} calls for us to {d}, subject to an exemption for tag {g}. For the exempt and for any other status, {n}."
        if k==2:
            return f"Office {s} / disposition: {n} when tagged {g} or whenever status differs from {x}. In the remaining case, {d}."
        if k==3:
            return f"Note for {s}. Look for status {x}. If present, {d}; if absent, {n}. A {g} tag overrides both and always means {n}."
        assert k==-1
        return f"{s}: {d} entries whose status is {x} unless they have tag {g}. {n.capitalize()} everything else."
    return "\n".join(line(p) for p in parts)


def groups(rs):
    out=defaultdict(list)
    for r in rs:
        out[r.site,r.include].append(r)
    return list(out.values())


def directive(d,text):
    _,_,statuses,tags=DOMAINS[d]
    return ("Extract both current office rules in order of appearance. Each has a special status "
            "and an exempt tag. Report the action when status matches and the exempt tag is absent."
            "\nUse the literal values, lowercase. Write exactly two lines. On each write three "
            "space-separated words: status tag action. No headings or commentary. "
            f"\nStatuses: {', '.join(statuses)}. Tags: {', '.join(tags)}. Actions: include, exclude.\n"+text)


def parse(d,names,reply):
    _,_,statuses,tags=DOMAINS[d]
    pattern=r"([a-z]+)[ \t]+([a-z]+)[ \t]+(include|exclude)"
    lines=reply.strip().splitlines()
    if len(lines)!=2:
        return None
    out=[]
    for name,line in zip(names,lines,strict=True):
        m=re.fullmatch(pattern,line.strip())
        if m is None or m[1] not in statuses or m[2] not in tags:
            return None
        out.append((name,*m.groups()))
    return out


def prompt(r,text):
    name,noun,states,tags=DOMAINS[r.domain]
    return (f"Review the {name} report. Decide whether to include this {noun}.\n{text}\n"
            f"Current {noun} {r.uid} at {r.site}: status {states[r.status]}, tag {tags[r.tag]}."
            "\nReturn a JSON boolean called value. Include is true and exclude is false.")


def execute(site,status,tag,parsed):
    if parsed is None:
        return None
    t,=filter(lambda t:t[0]==site,parsed)
    _,x,g,d=t
    return (d if status==x and tag!=g else reverse(d))=="include"
