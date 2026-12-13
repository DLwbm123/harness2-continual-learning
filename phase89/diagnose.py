"""Post-hoc diagnosis only. Inspect the first mismatch on newly lost conversations."""
from collections import Counter
from design89 import ARMS,HERE,stage
import json


def first(row,arm,reference):
    mask=0
    slot=ARMS.index(arm)
    for t,(decisions,want) in enumerate(zip(row,reference,strict=True)):
        mask |= decisions[slot]
        if mask!=want:
            kind=("extra" if mask&~want else "")+("missing" if want&~mask else "")
            return t,kind
    return None


def main():
    truth=[json.loads(line) for line in (stage(71)/"recorded"/"decisions.jsonl").read_text().splitlines()]
    for a,b in (("defined","mix"),("mix","local")):
        losses=Counter()
        gains=Counter()
        net=Counter()
        for line in (HERE/"recorded"/"decisions.jsonl").read_text().splitlines():
            tag,i,row=json.loads(line)
            if not tag.startswith("arrival") or tag=="arrival0":
                continue
            target=truth[i]
            l=first(row,a,target["truth"])
            r=first(row,b,target["truth"])
            net[target["service"]]+=int(r is None)-int(l is None)
            if l is None and r:
                losses[r[1],r[0]==0]+=1
            if l and r is None:
                gains[l[1],l[0]==0]+=1
        print(a,b,"rescued",gains,"harmed",losses)
        print("net change by service",sorted(net.items()))


if __name__=="__main__":
    main()
