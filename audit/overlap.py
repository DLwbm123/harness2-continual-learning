"""Check boilerplate overlap without exporting third-party text or document-level features."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import re
import sys

ROOT=Path(__file__).resolve().parent.parent
GROUPS={41:("base","adam","shared","joint"),
        43:("increment","pca","shared","protect","replay"),
        45:("protect","shared","soft","replay"),
        47:("protect","soft","known","lexical","pair")}


def words(t):
    tokens=re.findall("[a-z]+|#",re.sub("[0-9]+","#",t.lower()))
    return set(zip(tokens,tokens[1:],tokens[2:]))


def check(phase):
    inputs=json.loads((ROOT/"runs"/f"phase{phase}"/"inputs.json").read_text())
    source=[x for x in inputs if type(x["teacher"]) is bool]
    test=[x for x in inputs if x.get("split")=="future" or x.get("op")=="test"]
    assert all(r["teacher"] is None for r in test)
    assert {r["id"] for r in source}.isdisjoint({r["id"] for r in test})
    originals={x["text"][:1400].casefold() for x in source}
    postings=defaultdict(list)
    lengths=[]
    for i,r in enumerate(source):
        features=words(r["text"][:1400])
        lengths.append(len(features))
        for w in features:
            postings[w].append(i)
    near={}
    duplicates=0
    for r in test:
        text=r["text"][:1400]
        duplicates+=int(text.casefold() in originals)
        f=words(text)
        counts=Counter(i for w in f for i in postings.get(w,()))
        # intersection / (|a|+|b|-intersection) >= 4/5
        near[r["id"]]=any(9*n>=4*(len(f)+lengths[i]) for i,n in counts.items())
    out=dict(training=len(source),test=len(test),identical_prefix=duplicates,similar=sum(near.values()))
    raw=ROOT/f"phase{phase}"/"recorded"/"decisions.jsonl"
    if not raw.exists():
        return out
    answers=[x for x in map(json.loads,raw.read_text().splitlines()) if x["id"] in near]
    assert set(near)=={x["id"] for x in answers} and len(answers)==len(test)*{41:1,43:3,45:3,47:6}[phase]
    for pred,label in [(True,"similar_group"),(False,"other_group")]:
        g=[x for x in answers if near[x["id"]]==pred]
        out[label]=dict(n=len(g),correct={a:sum(x[a]==x["label"] for x in g) for a in GROUPS[phase]})
    return out


if __name__=="__main__":
    print(json.dumps({k:check(int(k)) for k in sys.argv[1:]},indent=2))
