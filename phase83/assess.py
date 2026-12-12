"""Post-exit matching. Public replay needs neither quoted strings nor character offsets."""
from plan83 import HERE,ROOT,ACTS,ARMS,TRAIN,JUDGES,batches,mentions,stage
from collections import Counter,defaultdict
import sys
import json
sys.path.insert(0,str(stage(53)))
from analysislib import stats
PAIRS=tuple(("condition",a) for a in ARMS if a!="condition")+(("long","extract"),("imitate","short"))


def convert(row,case,ref):
    name,i,actions=row
    numbered={}
    turns=[]
    for (locs,act),(_,now),truth in zip(actions,case["turns"],ref["state"],strict=True):
        words,offers=mentions(now,locs)
        assert [v[0] for v in act]==offers
        ids=[numbered.setdefault(w,len(numbered)+1) for w in words]
        target=[[numbered.get(v,-1) for v in vals] if vals else [0] for vals in truth]
        turns.append([ids,act,target])
    return [name,i,ref["service"],turns,[numbered.get(v,-1) for v in ref["end"]]]


def sanitize():
    folder=ROOT/"runs"/HERE.name
    d=json.loads((folder/"inputs.json").read_text())
    refs=json.loads((folder/"reference.json").read_text())
    cost=json.loads((folder/"complete.json").read_text())
    packed=[]
    with (folder/"decisions.jsonl").open() as f:
        for raw in f:
            p=json.loads(raw)
            tr=p[0].startswith("arrival")
            j=p[1]
            case=d["history" if tr else "dev"][j]
            ref=refs[j if tr else 5477+j]
            packed.append(convert(p,case,ref))
    return packed,cost


def follow(r):
    name,i,service,turns,call=r
    k=len(call)
    assert 1<=len(turns)<=8 and k>0
    choices={a:[0]*k for a in ARMS}
    metrics={a:Counter() for a in ARMS}
    possible=[{0} for _ in range(k)]
    all_candidates=set()
    reach=Counter()
    for ids,select,target in turns:
        assert len(ids)==len(set(ids)) and len(ids)<=k and all(v>0 for v in ids)
        assert len(select)==len(target)==k
        all_candidates.update(ids)
        key=(0,*ids)
        # The only legal transitions are a current proposal or a carried value.
        for j,(acts,want) in enumerate(zip(select,target,strict=True)):
            assert len(acts)==len(ACTS) and all(type(v)==int and 0<=v<=len(ids) for v in acts)
            assert acts[-1] in (0,acts[0])
            if name=="arrival0":
                assert all(acts[ACTS.index(a)]==acts[1] for a in TRAIN)
            if possible[j]:
                possible[j]=(possible[j]|set(ids)).intersection(want)
            for a,index in zip(ACTS,acts,strict=True):
                if index:
                    choices[a][j]=key[index]
                    if a=="condition" and not choices["first"][j]:
                        choices["first"][j]=key[index]
        present=[0 not in goal for goal in target]
        for a,state in choices.items():
            flags=[v in pool for v,pool in zip(state,target,strict=True)]
            bits=list(map(bool,state))
            z=metrics[a]
            z["turn"]+=int(all(flags))
            z["field"]+=sum(flags)
            z["values"]+=sum(p and v for p,v in zip(present,flags))
            z["keys"]+=int(bits==present)
            z["early"]+=int(all(bits) and not all(present))
            z["miss"]+=int(not all(bits) and all(present))
            z["final"]=int(all(flags))
        reach["turns"]+=1
        reach["slots"]+=k
        reach["positive"]+=sum(present)
        reach["proposed"]+=sum(bool(v[0]) for v in select)
        reach["compared"]+=len(ids)*k
    assert all(u in all_candidates or u==-1 for u in call)
    reach["reachable"]=int(all(possible))
    reach["fields"]=k
    reach["anchors"]=sum(v!=-1 for v in call)
    reach["call_possible"]=int(-1 not in call)
    for a,z in metrics.items():
        z["joint"]=int(z["turn"]==len(turns))
        z["filled"]=int(z["keys"]==len(turns))
        z["call"]=int(choices[a]==call)
        assert z["joint"]<=reach["reachable"] and z["call"]<=reach["call_possible"]
    return dict(site=service,metrics=metrics,counts=reach)


def totals(items):
    c=Counter()
    for g in items:
        c.update(g["counts"])
    return dict(n=len(items),counts=c,**{k:{a:sum(z["metrics"][a][k] for z in items) for a in ARMS}
                  for k in ("joint","filled","final","call","turn","keys","values","field","early","miss")})


def compare(items,key="joint"):
    rows=[dict(site=r["site"],stratum=0,**{a:r["metrics"][a][key] for a in ARMS}) for r in items]
    return stats(rows,ARMS,PAIRS,830)


def retention(before,after):
    rows=[]
    for u,v in zip(before,after,strict=True):
        assert u["site"]==v["site"] and u["counts"]==v["counts"]
        rows.append(dict(stratum=0,site=u["site"],**{f"{a}_{s}":r["metrics"][a]["joint"]
            for a in ARMS for s,r in (("before",u),("after",v))}))
    arms=list(rows[0])[2:]
    return stats(rows,arms,[(a+"_after",a+"_before") for a in ARMS],830)


def usage(cost,names):
    calls={a:Counter() for a in ARMS}
    for entry in cost["quotes"]:
        if entry["name"].split("_")[0] in {k.replace("last","dev") for k in names}:
            for u in calls.values():
                u.update({k:entry[k] for k in ("n","tokens","seconds","generated")})
    for entry in cost["parts"]:
        task,_,method=entry["name"].split("_")
        if task not in names:
            continue
        for a in ARMS:
            active="condition" if a in ("own","first") else a
            if active in TRAIN and task=="arrival0":
                active="long"
            if active==method:
                for k in ("n","tokens","seconds"):
                    calls[a][k]+=entry[k]
                calls[a]["generated"]+=entry["n"]
    return calls


def score(rows,cost):
    source=list(map(json.loads,(stage(71)/"recorded"/"decisions.jsonl").read_text().splitlines()))
    hist,dev=source[:5477],source[5477:]
    groups,valid=[batches([r["service"] for r in sample]) for sample in (hist,dev)]
    blocks=defaultdict(list)
    for row in rows:
        blocks[row[0]].append(row)
    cases={}
    expected={}
    gen={}
    def block(name,ids,ref):
        selected=blocks.pop(name)
        assert [r[1] for r in selected]==ids
        req=Counter()
        judges=Counter()
        for r,i in zip(selected,ids,strict=True):
            src=ref[i]
            assert r[2]==src["service"] and len(r[3])==len(src["truth"]) and len(r[4])==src["n"]
            for t,(opts,decisions,gold) in enumerate(r[3]):
                assert sum(1<<k for k,v in enumerate(gold) if v!=[0])==src["truth"][t]
                req[t]+=len(gold)
                judges[t]+=len(opts)*len(gold)
        for t,n in req.items():
            if not name.startswith("last"):
                gen[name+f"_{t}"]=n
            if judges[t]:
                for a in JUDGES[:2] if name=="arrival0" else JUDGES:
                    expected[name+f"_{t}_{a}"]=judges[t]
        cases[name]=[follow(r) for r in selected]
    for t in range(7):
        block(f"arrival{t}",groups[t],hist)
        block(f"dev{t}",valid[t],dev)
        if t!=6:
            block(f"last{t}",valid[t],dev)
        rec=cost["updates"][t]
        c=totals(cases[f"arrival{t}"])["counts"]
        assert (rec["fields"],rec["anchors"],rec["rows"])==(c["fields"],c["anchors"],c["compared"])
    assert not blocks
    assert {p["name"]:p["n"] for p in cost["parts"]}==expected and len(cost["parts"])==len(expected)
    assert {p["name"]:p["n"] for p in cost["quotes"]}==gen and len(cost["quotes"])==len(gen)
    def collect(names):
        return [row for n in names for row in cases[n]]
    later=[f"arrival{k}" for k in range(1,7)]
    prior=[f"dev{k}" for k in range(6)]
    final=[f"last{k}" for k in range(6)]
    old,now=collect(prior),collect(final)
    end=now+cases["dev6"]
    history=collect(later)
    bill=dict(final=usage(cost,final+["dev6"]),arrival=usage(cost,["arrival0",*later]))
    q=bill["final"]
    summary=dict(joint=compare(end),final=compare(end,"final"),keys=compare(end,"filled"),
                 call=compare(end,"call"),arrival=compare(history),immediate=compare(old+cases["dev6"]))
    d=summary["joint"]["diff"]
    hold=retention(old,now)
    positive=lambda a:d["condition-"+a][1]>0
    gates=dict(main=all(map(positive,("extract","short","imitate","point"))) and d["condition-long"][1]>=-.01,
               cost=all(q["condition"][k]<q["long"][k] for k in ("tokens","seconds")),
               transfer=summary["arrival"]["diff"]["condition-imitate"][1]>0,
               retention=hold["diff"]["condition_after-condition_before"][1]>=-.01,
               **{k:positive(k) for k in ("anchored","own","first")})
    return dict(summary=summary,retention=hold,usage=bill,per_group={k:totals(v) for k,v in cases.items()},
                arrival=totals(history),final=totals(end),passed=gates)


def main():
    out=HERE/"recorded"
    if sys.argv[1:]==["replay"]:
        old=json.loads((out/"summary.json").read_text())
        rows=list(map(json.loads,(out/"decisions.jsonl").read_text().splitlines()))
        assert old==json.loads(json.dumps(dict(**score(rows,old["cost"]),cost=old["cost"])))
        print("replay",len(rows),old["passed"])
    else:
        assert len(sys.argv)==1
        rows,cost=sanitize()
        report=dict(**score(rows,cost),cost=cost)
        out.mkdir(exist_ok=True)
        (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
        (out/"decisions.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows))
        print("scored",len(rows),report["passed"])


if __name__=="__main__":
    main()
