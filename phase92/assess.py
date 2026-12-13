"""Reconstruct shared candidate ceilings and every field action without publishing any spans."""
from program92 import HERE,ROOT,stage,batches,WAYS,ARMS,norm
from plan83 import ACTS,mentions
from collections import Counter,defaultdict
import json
import sys
sys.path.insert(0,str(stage(53)))
from analysislib import stats

COMP=tuple(("repair",k) for k in ARMS if k!="repair")


def convert(new,old,case,ref):
    tag,i,rows=new
    assert old[:2]==[tag,i]
    code={}
    def label(v):
        return code.setdefault(v,len(code)+1)
    def read(v):
        return code.get(v,-1)
    turns=[]
    for slots,(orig,acts),(_,msg),truth in zip(rows,old[-1],case["turns"],ref["state"],strict=True):
        words,_=mentions(msg,orig)
        ids=[label(w) for w in words]
        select=[0,*ids]
        actions=[]
        for request,before in zip(slots,acts,strict=True):
            gate,*spans=request
            row=[gate,*[select[before[ACTS.index(a)]] for a in ("extract","long","condition")]]
            for a,b in spans:
                text=norm(msg)
                assert 0<=a<b<=len(text)
                row.append(label(text[a:b]))
            actions.append(row)
        target=[[read(v) for v in state] if state else [0] for state in truth]
        turns.append([ids,actions,target])
    return [tag,i,ref["service"],turns,[read(v) for v in ref["end"]]]


def prepare():
    path=ROOT/"runs"
    orig=path/"phase83"
    new=path/"phase92"
    d=json.loads((orig/"inputs.json").read_text())
    truth=json.loads((orig/"reference.json").read_text())
    rows=[]
    with (new/"decisions.jsonl").open() as f,(orig/"decisions.jsonl").open() as g:
        for x,y in zip(f,g,strict=True):
            entry=json.loads(x)
            name,i=entry[:2]
            training=name.startswith("arrival")
            ref=truth[i if training else 5477+i]
            case=d["history" if training else "dev"][i]
            rows.append(convert(entry,json.loads(y),case,ref))
    return rows,json.loads((new/"complete.json").read_text())


def compute(row):
    tag,i,service,turns,end=row
    n=len(end)
    state={a:[0]*n for a in ARMS}
    m={a:Counter() for a in ARMS}
    q=Counter(fields=n,turns=len(turns),slots=n*len(turns))
    old=[{0} for k in end]
    for ids,actions,wanted in turns:
        assert len(actions)==len(wanted)==n
        assert all(len(v)==4+(0 if tag=="arrival0" else len(WAYS)) for v in actions)
        for j,(v,pool) in enumerate(zip(actions,wanted,strict=True)):
            native,raw,long,prior,*offers=v
            assert set(v[1:4])<=set([0,*ids]) and native in (0,1)
            assert all(type(a)==int and a>0 for a in offers)
            if old[j]:
                old[j]=(old[j]|set(ids))&set(pool)
            acts=dict(extract=raw,long=long,previous=prior,gated=raw if native else 0)
            for k,w in enumerate(WAYS):
                acts[w]=raw if tag=="arrival0" else (offers[k] if native else 0)
            acts["first"]=acts["repair"] if not state["first"][j] else 0
            for a,word in acts.items():
                if word:
                    state[a][j]=word
            q.update(positive=int(0 not in pool),gates=native)
        for a,c in state.items():
            flags=[val in options for val,options in zip(c,wanted,strict=True)]
            positive=[0 not in options for options in wanted]
            m[a].update(turn=int(all(flags)),unit=sum(flags),values=sum(u and v for u,v in zip(positive,flags)),
                        keys=int(list(map(bool,c))==positive))
            m[a]["final"]=int(all(flags))
    q["old_possible"]=int(all(old))
    for a,counts in m.items():
        counts.update(joint=int(counts["turn"]==len(turns)),filled=int(counts["keys"]==len(turns)),
                      call=int(state[a]==end))
    assert all(m[a]["joint"]<=q["old_possible"] for a in ("extract","long","previous","gated"))
    q["rescued"]=int(not all(old) and m["repair"]["joint"])
    q["missed"]=int(all(old) and not m["repair"]["joint"])
    q["added"]=int(m["repair"]["joint"]>m["previous"]["joint"])
    q["lost"]=int(m["repair"]["joint"]<m["previous"]["joint"])
    return dict(i=i,site=service,counts=q,metrics=m)


def combined(items):
    q=Counter()
    for r in items:
        q.update(r["counts"])
    by={k:{a:sum(r["metrics"][a][k] for r in items) for a in ARMS} for k in
        ("joint","filled","turn","final","values","unit","call")}
    return dict(counts=q,n=len(items),**by)


def summary(items,k="joint"):
    return stats([dict(stratum=0,site=r["site"],**{a:r["metrics"][a][k] for a in ARMS}) for r in items],
                 ARMS,COMP,920)


def keep(before,after):
    data=[]
    for a,b in zip(before,after,strict=True):
        assert (a["i"],a["site"])==(b["i"],b["site"])
        data.append(dict(stratum=0,site=a["site"],**{k+tag:r["metrics"][k]["joint"] for k in ARMS
                    for tag,r in (("_before",a),("_after",b))}))
    return stats(data,list(data[0])[2:],[(a+"_after",a+"_before") for a in ARMS],920)


def score(rows,cost):
    baseline=json.loads((stage(83)/"recorded"/"summary.json").read_text())
    source=list(map(json.loads,(stage(71)/"recorded"/"decisions.jsonl").read_text().splitlines()))
    expected={}
    for part,prefix in ((source[:5477],"arrival"),(source[5477:],"dev")):
        for t,ids in enumerate(batches([r["service"] for r in part])):
            tags=[prefix+str(t)]
            if prefix=="dev" and t<6:
                tags.append(f"last{t}")
            for tag in tags:
                expected[tag]=[(i,part[i]["service"],part[i]["n"],len(part[i]["truth"])) for i in ids]
    by=defaultdict(list)
    for row in rows:
        by[row[0]].append(row)
    assert set(by)==set(expected)
    log={d["name"]:d for d in cost["parts"]}
    assert set(log)==set(expected) and len(log)==len(cost["parts"])
    packs={}
    for tag,users in expected.items():
        assert [(r[1],r[2],len(r[4]),len(r[3])) for r in by[tag]]==users
        packs[tag]=[compute(r) for r in by[tag]]
        sums=combined(packs[tag])
        ref=baseline["per_group"][tag]
        assert sums["counts"]["old_possible"]==ref["counts"]["reachable"]
        for k in ("joint","final","call","values","filled"):
            assert all(sums[k][a]==ref[k][b] for a,b in (("extract","extract"),("long","long"),("previous","condition")))
        p=log[tag]
        assert p["n"]==sums["counts"]["slots"]<=p["units"]<=p["tokens"]
    assert len(cost["updates"])==7
    for t,e in enumerate(cost["updates"]):
        assert e["fields"]==combined(packs[f"arrival{t}"])["counts"]["fields"]
        assert e["aligned"]==e["echoes"]+e["added"]<=e["fields"]
    def collect(tags):
        return [item for tag in tags for item in packs[tag]]
    def bill(tags):
        return {k:sum(log[name][k] for name in tags) for k in ("seconds","tokens","units","readout","n")}
    p=[f"dev{j}" for j in range(6)]
    q=[f"last{j}" for j in range(6)]
    fresh=[f"arrival{j}" for j in range(1,7)]
    old,now,arrived=map(collect,(p,q,fresh))
    end=now+packs["dev6"]
    hold=keep(old,now)
    report={k:summary(end,h) for k,h in (("joint","joint"),("final","final"),("keys","filled"),("call","call"))}
    report.update(arrival=summary(arrived),immediate=summary(old+packs["dev6"]))
    def positive(a):
        return report["joint"]["diff"]["repair-"+a][1]>0
    checks=dict(outcome=all(positive(a) for a in ("extract","gated","copy","previous")) and
                report["joint"]["diff"]["repair-long"][1]>=-.01,
                new=report["arrival"]["diff"]["repair-copy"][1]>0,
                retention=hold["diff"]["repair_after-repair_before"][1]>=-.01)
    checks.update(main=all(checks.values()),**{a:positive(a) for a in ("limited","anchored","point","equal","first")})
    return dict(summary=report,final=combined(end),arrival=combined(arrived),retention=hold,passed=checks,
                groups={k:combined(v) for k,v in packs.items()},usage=dict(final=bill(q+["dev6"]),
                history=bill(["arrival0",*fresh])))


def main():
    folder=HERE/"recorded"
    if sys.argv[1:]==["replay"]:
        rows=list(map(json.loads,(folder/"decisions.jsonl").read_text().splitlines()))
        d=json.loads((folder/"summary.json").read_text())
        assert d==json.loads(json.dumps(dict(**score(rows,d["cost"]),cost=d["cost"])))
    else:
        assert len(sys.argv)==1
        rows,cost=prepare()
        d=dict(**score(rows,cost),cost=cost)
        folder.mkdir(exist_ok=True)
        (folder/"summary.json").write_text(json.dumps(d,indent=2)+"\n")
        (folder/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
    print("checked",len(rows),d["passed"])


if __name__=="__main__":
    main()
