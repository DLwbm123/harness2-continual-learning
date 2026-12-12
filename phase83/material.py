"""Read the cached training split. Ship only observed dialogues and eventual historical call parameters."""
from plan83 import ROOT,HERE,norm
import json
import time
import gzip


def prepare():
    source=ROOT/"runs"/"phase71"
    out=ROOT/"runs"/HERE.name
    out.mkdir(exist_ok=True,parents=True)
    if not (out/"start").exists():
        (out/"start").write_text(str(time.time()))
    d=json.loads((source/"inputs.json").read_text())
    history=[c for b in d["batches"] for c in b["cases"]]
    dev=d["dev"]
    refs=json.loads((source/"reference.json").read_text())["rows"]
    assert len(history)==5477 and len(dev)==1040 and len(refs)==len(history)+len(dev)
    lookup={row["index"]:i for i,row in enumerate(refs)}
    data=history+dev
    keys=[None]*len(refs)
    position=-1
    for shard in sorted((source/"train").glob("dialogues_*.json.gz")):
        with gzip.open(shard,"rt") as f:
            for rec in json.load(f):
                position+=1
                if position not in lookup:
                    continue
                i=lookup[position]
                case=data[i]
                spec=d["specs"][case["spec"]]
                service=spec["service"]
                fields=[v[0] for v in spec["fields"]]
                actual=[]
                for j,(_,message) in enumerate(case["turns"]):
                    user=rec["turns"][2*j]
                    assert user["speaker"]=="USER" and message==user["utterance"][:700]
                    frame=next(z for z in user["frames"] if z["service"]==service)
                    state=frame["state"]["slot_values"]
                    actual.append([list(dict.fromkeys(norm(a) for a in state.get(k,[]))) for k in fields])
                checked=[sum((1<<k) for k,v in enumerate(row) if v) for row in actual]
                assert checked==refs[i]["truth"]
                system=rec["turns"][2*len(actual)-1]
                call,=[u["service_call"] for u in system["frames"] if u.get("service_call")]
                assert call["method"]==spec["intent"]
                keys[i]=dict(service=refs[i]["service"],state=actual,
                             end=[norm(call["parameters"][k]) for k in fields])
    assert all(keys)
    worker=dict(specs=d["specs"],history=history,dev=dev,feedback=[r["end"] for r in keys[:len(history)]])
    for key,body in (("inputs",worker),("reference",keys)):
        path=out/(key+".json")
        path.write_text(json.dumps(body,separators=(",",":"))+"\n")
        print(key,len(body),path.stat().st_size)


if __name__=="__main__":
    prepare()
