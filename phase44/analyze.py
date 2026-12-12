"""Paired replication and stress test. Rebuild both branches from shared prefixes."""
import gzip
import json
import sys
from statistics import mean
from paired import HERE,phase,load,SIDES,plan,worlds,rollout,unpack

prev=load(phase(42)/"analyze.py","judge42")
REFS=("filter","diffuse","adapt_state","adapt_memory","recent","dual","state")


def transfer(rows):
    return dict(performance=prev.performance(rows),effect=prev.compare(rows,"adapt",REFS,440))


def read_gzip(path):
    with gzip.open(path,"rt") as f:
        return list(map(json.loads,f))


def paired_report(calls,binding,info):
    query=[]
    decisions=[]
    output=dict(cost=info)
    for side in SIDES:
        branch=unpack(calls,side)
        assert len(branch)==6912
        observed,x,y=prev.score(branch,iter(binding[side]),"44",side,plan,worlds,rollout)
        assert len(y)==17280 and len(x)==8640
        report=prev.summarize(observed,x,y,dict(read=len(branch),bindings=len(x)),440)
        report["transfer"]=transfer(y)
        report["shift_timing"]={str(start):transfer([r for r in y if start<=r["cycle"]<start+4])
                                for start in (8,12)}
        report["source_weights"]={str(i):mean(r["source_weight"] for r in x if r["cycle"]==i)
                                  for i in range(8,16)}
        output[side]=report
        query.extend(dict(side=side,**r) for r in y)
        decisions.extend(dict(side=side,**r) for r in x)
    assert len(calls)==info["read"] and len(decisions)==info["bindings"]
    identity=("domain","form","kind","index","cycle","step","site","stage")
    effect=[]
    for left,right in zip(query[:17280],query[17280:],strict=True):
        assert all(left[k]==right[k] for k in identity)
        # Difference in differences, two rows per pair. The final effect is doubled.
        effect.append(dict(**{k:right[k] for k in identity},ok=dict(
            after=right["ok"]["adapt"],baseline=right["ok"]["filter"])))
        effect.append(dict(**{k:left[k] for k in identity},ok=dict(
            after=left["ok"]["filter"],baseline=left["ok"]["adapt"])))
    output["interaction"]=[2*x for x in prev.compare(effect,"after",["baseline"],440)["baseline"]]
    output["both"]=transfer(query)
    output["untrained"]=transfer([r for r in query if r["domain"]!="ledger"])
    output["new_phrases"]=transfer([r for r in query if r["form"]==10])
    repeat,shift=[output[k]["transfer"]["effect"] for k in SIDES]
    both=output["both"]["effect"]
    output["passed"]=dict(repeat_sample=output["repeat"]["passed"]["primary"],
        transfer=shift["filter"][1]>0 and repeat["filter"][1]>=-.01,
        both_fixed=both["filter"][1]>0 and both["diffuse"][1]>0,
        parameters=both["adapt_memory"][1]>0)
    return output,decisions,query


def main():
    replay=sys.argv[1:]==["replay"]
    if replay:
        root=HERE/"recorded"
        saved=json.loads((root/"summary.json").read_text())
        meta=saved["cost"]
        calls=read_gzip(root/"calls.jsonl.gz")
        pairs=read_gzip(root/"bindings.jsonl.gz")
        expected={s:[] for s in SIDES}
        for p in pairs:
            side=p.pop("side")
            expected[side].append(p)
    else:
        meta=json.loads((HERE/"complete.json").read_text())
        calls=list(map(json.loads,(HERE/"calls.jsonl").read_text().splitlines()))
        expected={s:list(map(json.loads,(HERE/("decisions-"+s+".jsonl")).read_text().splitlines()))
                  for s in SIDES}
    assert len(calls)==10368 and all(set(c)==set(prev.key(c)) for c in calls)
    out,decisions,query=paired_report(calls,expected,meta)
    if replay:
        assert out==saved
    else:
        dest=HERE/"export"
        dest.mkdir(exist_ok=True)
        for k,items in (("calls",calls),("bindings",decisions),("queries",query)):
            prev.write(dest/(k+".jsonl.gz"),items)
        (dest/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out["passed"],out["interaction"])
    for k in SIDES:
        print(k,out[k]["total"]["correct"],out[k]["transfer"]["effect"])


if __name__=="__main__":
    main()
