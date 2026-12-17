"""Audit the common-customer-opening sensitivity check without exposing conversations."""
from collections import Counter
import json
from score import ROOT, read, summarize, paired


def compare(root=ROOT):
    summary = {}
    alloc = read(root, "allocation")
    for key in ("simple","complex"):
        seed = read(root,"seed-"+key)
        before = seed["rows"]
        ids = alloc[key]["eval"]
        assert [x["id"] for x in before]==ids
        result = {}
        for sub in ("primary", "official_test", "active_seed"):
            keep = set(ids)
            if sub=="official_test":
                keep=set(alloc[key]["test"])
            if sub=="active_seed":
                keep={r["id"] for r in before if r["calls"].get("agent_response",0)}
            baseline=[r for r in before if r["id"] in keep]
            result[sub]={"seed":summarize(baseline)}
            final={}
            for label in ("vanilla","protected"):
                observed=read(root,label+"-"+key)
                fixed=read(root/"paired",label+"-"+key)
                assert fixed["state"]==observed["state"]
                assert [r["id"] for r in fixed["rows"]]==[r["id"] for r in observed["rows"]]==ids
                assert set(fixed["original"])==set(fixed["route"])==set(ids)
                for s,old,new in zip(before,observed["rows"],fixed["rows"]):
                    i=s["id"]
                    event=fixed["original"][i]
                    route=fixed["route"][i]
                    assert set(event)=={"match","before","after"}
                    assert event["before"]==bool(s["calls"].get("agent_response",0))
                    assert event["after"]==bool(old["calls"].get("agent_response",0))
                    if route=="identical":
                        assert seed["state"]==observed["state"] and s==new
                    elif route=="early":
                        assert not event["before"] and s==new
                    elif route=="exact":
                        assert event["match"] and old==new
                    else:
                        assert route=="replay" and event["before"] and not event["match"]
                        assert new["calls"].get("agent_response",0)
                    assert new["ok"]==int(new["db"]==1 and new["nl"]!=0)
                prior=[v for i,v in fixed["original"].items() if i in keep]
                routes=Counter(v for i,v in fixed["route"].items() if i in keep)
                final[label]=[x for x in fixed["rows"] if x["id"] in keep]
                original=[x for x in observed["rows"] if x["id"] in keep]
                result[sub][label]=dict(routes=dict(routes),original_same_opening=sum(x["match"] for x in prior),
                            one_side_without_turn=sum(x["before"]!=x["after"] for x in prior),
                            original_delta=paired(baseline,original), fixed_delta=paired(baseline,final[label]),
                            fixed_score=summarize(final[label]))
            result[sub]["protected_minus_vanilla"]=paired(final["vanilla"],final["protected"])
        summary[key]=result
    return summary


if __name__=="__main__":
    out=compare()
    (ROOT/"paired/summary.json").write_text(json.dumps(out,indent=2)+"\n")
    for key,report in out.items():
        for split,obj in report.items():
            print(key,split,"seed",obj["seed"]["correct"],"/",obj["seed"]["n"])
            for label in ("vanilla","protected"):
                r=obj[label]
                print(label,r["fixed_score"]["correct"],"gain/loss",
                      r["fixed_delta"]["wrong_to_right"],r["fixed_delta"]["right_to_wrong"],
                      "routes",r["routes"])
