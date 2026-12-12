"""The model only receives request text, codes, order, public tables and historical receipts."""
from case87 import stage,HERE,ROOT,SCENES,SEEDS,N,D,K
import sys
import random
import time
import json
sys.path.insert(0,str(stage(69)))
from multidata import DOMAIN


def targets():
    with (stage(69)/"recorded"/"decisions.jsonl").open() as f:
        y=[json.loads(next(f))["target"] for _ in range(N+D)]
        assert not f.readline() and set(y)==set(range(K))
    return y


def versions(seed):
    rng=random.Random(seed+1000)
    table=[]
    for _ in range(31):
        a=[i//15 for i in range(150)]
        rng.shuffle(a)
        table.append(a)
    return table


def order(y,seed,scene):
    rng=random.Random(seed)
    parts=[[[] for _ in range(10)] for _ in range(3)]
    for i in range(K):
        entries=[j for j,q in enumerate(y[:N]) if q==i]
        rng.shuffle(entries)
        cuts=(0,4*len(entries)//10,7*len(entries)//10,len(entries))
        for t in range(3):
            parts[t][DOMAIN[i]]+=entries[cuts[t]:cuts[t+1]]
    names=[]
    ids=[]
    for section in parts:
        p=list(range(10))
        rng.shuffle(p)
        for g in p:
            rng.shuffle(section[g])
            names.append(g)
            ids.append(section[g])
    if scene=="pair":
        twist=random.Random(3000+seed)
        for start in (10,20):
            blocks=ids[start:start+10]
            moving=[b[:len(b)//4] for b in blocks]
            for j,b in enumerate(blocks):
                group=b[len(b)//4:]+moving[(j+1)%10]
                twist.shuffle(group)
                ids[start+j]=group
    elif scene=="overlap":
        twist=random.Random(4000+seed)
        for j in range(1,10):
            pos=10+names[10:20].index(names[j-1])
            n=len(ids[j])//3
            ids[j]+=ids[pos][:n]
            ids[pos]=ids[pos][n:]
            twist.shuffle(ids[j])
    else:
        assert scene=="solo"
    assert sorted(sum(ids,[]))==list(range(N))
    assert min(map(len,ids))>=8
    check=[[j for j in range(N,N+D) if DOMAIN[y[j]]==g] for g in names[:10]]
    assert sorted(sum(check,[]))==list(range(N,N+D))
    valid=random.Random(seed+5000)
    for row in check:
        valid.shuffle(row)
    versions_now=versions(seed)
    batches=[dict(ids=group,table=p,receipt=[p[y[i]] for i in group]) for group,p in zip(ids,versions_now[:-1],strict=True)]
    return dict(batches=batches,check=check),names,versions_now


def qualified():
    result=json.loads((stage(86)/"recorded"/"summary.json").read_text())
    s=result["worlds"]["pure"]["summary"]["repeat"]["diff"]
    return result["passed"]["fidelity"] and s["union-old_local"][1]>=-.01 and s["union-mixture"][1]>0


def main():
    assert qualified()
    dest=ROOT/"runs"/HERE.name
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/"start").exists():
        (dest/"start").write_text(str(time.time()))
    initial=json.loads((ROOT/"runs"/"phase69"/"inputs.json").read_text())
    words=[q["text"] for b in initial["train"] for q in b]+initial["test"]
    assert len(words)==N+D and all(type(w)==str for w in words)
    y=targets()
    flows=[[order(y,s,a)[0] for s in SEEDS] for a in SCENES]
    out=dest/"inputs.json"
    out.write_text(json.dumps(dict(terms=initial["terms"],words=words,flows=flows),separators=(",",":"))+"\n")
    print(len(flows),len(flows[0]),out.stat().st_size)


if __name__=="__main__":
    main()
