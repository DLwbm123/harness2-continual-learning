"""Produce only structural statistics from private episodes. No conversational content is exported."""
import json
from collections import Counter
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def inspect_run(prev, match=None):
    groups=read(prev/"output/allocation.json")
    result={}
    for label in ("seed","vanilla","protected"):
        state=read(prev/"output"/(label+"-simple.json"))["state"]
        out=prev/"record/episodes"/state
        flow=read(out/"workflow.spec")
        seed=read(prev/"output/seed-simple.json")["state"]
        original=read(prev/"record/episodes"/seed/"workflow.spec")
        result[label]=dict(state=state, core_unchanged=flow["core"]==original["core"],
                           nodes=[dict(when=n["when"], mode=n["mode"], copied=n in original["nodes"])
                                  for n in flow["nodes"]], groups={})
        for difficulty in ("simple","complex"):
            key=label+"-"+difficulty+".json"
            views={"main":(prev,read(prev/"output"/key))}
            if match is not None and label!="seed":
                views["fixed"]=(match,read(match/"output"/key))
            for name,(root,block) in views.items():
                totals=Counter()
                same=Counter()
                assert [r["id"] for r in block["rows"]]==groups[difficulty]["eval"]
                for row in block["rows"]:
                    i=row["id"]
                    route=block.get("route",{}).get(i,"original")
                    p=out
                    if route=="replay":
                        p=root/"record/episodes"/state
                    elif route=="early":
                        p=prev/"record/episodes"/seed
                    trace=read(p/(i+".trace"))["result"]["messages"]
                    calls=[tuple(t["name"] for t in m["tool_calls"]) for m in trace
                           if m["role"]=="assistant" and m.get("tool_calls")]
                    totals["n"]+=1
                    if not calls:
                        totals["no_tool"]+=1
                    else:
                        first=calls[0]
                        if len(first)==1 and first[0] in {"find_user_id_by_email","find_user_id_by_name_zip"}:
                            totals["only_identity_lookup_first"]+=1
                        totals["tool_requested"]+=1
                        totals["later_product_lookup"]+=any("get_product_details" in names for names in calls[1:])
                        totals["later_order_lookup"]+=any("get_order_details" in names for names in calls[1:])
                    same[str(row["calls"].get("adviser",0))]+=1
                result[label]["groups"][difficulty+"_"+name]=dict(first_tool=dict(totals),adviser_counts=dict(same))
    return result


if __name__=="__main__":
    import sys
    print(json.dumps(inspect_run(*map(Path,sys.argv[1:])),indent=2))
