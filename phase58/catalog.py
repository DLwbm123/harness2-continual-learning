"""Synthetic revisions attached to public utterances. No actual transactions."""
import random
from pathlib import Path
from itertools import chain
import re
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ALPHABET="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789αβγδεζηθικλμνξο"
assert len(ALPHABET)==len(set(ALPHABET))==77


def plans(seed,n=8):
    rng=random.Random(seed)
    ids=list(range(77))
    rng.shuffle(ids)
    curr=[ids[i:i+7] for i in range(0,77,7)]
    tables=[]
    for step in range(n):
        code=[None]*77
        for g,row in enumerate(curr):
            assert len(row)==7
            for i in row:
                code[i]=g
        assert sorted(chain(*curr))==list(range(77))
        if tables:
            assert sum(x!=y for x,y in zip(code,tables[-1]))==44
        tables.append(code)
        order=list(range(11))
        rng.shuffle(order)
        shift=rng.randint(1,10)
        for group in curr:
            rng.shuffle(group)
        new=[g[:3] for g in curr]
        for j,src in enumerate(order):
            new[order[(j+shift)%11]].extend(curr[src][3:])
        curr=new
    return tables


def canonical(t):
    return re.sub(r"[\W_]+"," ",t.casefold()).strip()


def menu(terms):
    return ("Assign the request to its most specific service intent. Output one code only.\n"+
             "\n".join(c+" "+term.replace("_"," ") for c,term in zip(ALPHABET,terms,strict=True))
             +"\nRequest: ")


def prompt(prefix,text):
    return prefix+text+"\nCode:"
