"""Public rule vocabulary, execution and inference from observed receipts."""
from itertools import product
import re
DOMAINS=(
    ("ledger","item",("void","pending","cleared"),("web","desk","partner")),
    ("warehouse","shipment",("returned","buffered","packed"),("rail","road","sea")),
    ("support","ticket",("resolved","open","paused"),("email","chat","phone")),
)
LETTERS="ABCDEFGH"
ARMS=("raw_base","raw_set","base","hard","uniform","set")
STATES=list(product(range(3),repeat=2))
MEANINGS=("S but not T","both S and T","at least one of S and T","exactly one of S and T")


def action(a,i,j):
    return bool((i and not j,i and j,i or j,i!=j)[a%4]) != (a>=4)


def find(text,values):
    hits=[(v,m) for v in values for m in re.finditer(r"\b"+v+r"\b",text)]
    assert len(hits)==1,(text,hits)
    return hits[0][0]


def read(d,site,notice):
    _,_,ss,tt=DOMAINS[d]
    text,=[s for s in notice.splitlines() if s.startswith(site+": ")]
    s,t=find(text,ss),find(text,tt)
    return text[len(site)+2:],ss.index(s),tt.index(t)


def allowed(r):
    _,s,t=read(r["d"],r["site"],r["notice"])
    return [all(action(a,x==s,y==t)==z for x,y,z in r["obs"]) for a in range(8)]


def prompt(r,abstract):
    name,_,ss,tt=DOMAINS[r["d"]]
    text,s,t=read(r["d"],r["site"],r["notice"])
    status,tag=ss[s],tt[t]
    if abstract:
        for src,dst in ((status,"STATE"),(tag,"TAG")):
            text=re.sub(r"\b"+src+r"\b",dst,text)
        status,tag="STATE","TAG"
    menu=" ".join(f"{LETTERS[i]}: {a}." for i,a in enumerate(MEANINGS))
    return (f"Read one {name} policy. S means status is {status}; T means tag is {tag}.\n"
            "Identify precisely the condition for INCLUSION. Choose a letter.\n"
            +menu+" E, F, G, H are the logical complements of A, B, C, D respectively."
            +"\nPolicy: "+text+"\nAnswer with the letter alone.")
