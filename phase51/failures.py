"""Describe recorded protocol violations independently of correctness. Keep them in all scores."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import re
from questions import OPS,parse,delivery

ROOT=Path(__file__).resolve().parent


def reason(r):
    t=r["call"].strip()
    selected=parse(r,t)
    assert selected==r["choice"]
    if selected is not None:
        return "selected" if selected==r["op"] else "other_operation"
    if not t:
        return "empty"
    if "<tool_call>" not in t:
        return "function_without_wrapper" if "<function=" in t else "no_call"
    if t.count("<tool_call>")>1 or t.count("</tool_call>")>1:
        return "multiple_wrappers"
    if not t.endswith("</tool_call>"):
        return "missing_close_or_trailing"
    f=re.findall(r"<function=([^>]+)>",t)
    if len(f)!=1:
        return "function_format"
    if f[0] not in r["menu"]:
        return "unregistered_name"
    params=re.findall(r"<parameter=([^>]+)>([^<]*)</parameter>",t)
    if len(params)!=1 or params[0][0]!="batch":
        return "batch_parameter_format"
    if params[0][1].strip()!=r["code"]:
        return "wrong_batch"
    return "other_format"


def diagnostic(rows):
    c=Counter(reason(r) for r in rows)
    assert sum(c.values())==len(rows)
    by_form=defaultdict(Counter)
    for r in rows:
        by_form[r["op"]+"_"+str(r["form"])][reason(r)]+=1
    return dict(n=len(rows),calls=c,by_form=by_form)


def summary(rows):
    assert len(rows)==1140
    end=[r for r in rows if r["stage"]==3]
    last={(r["batch"],r["op"]):r for r in end}
    init=[r for r in rows if OPS.index(r["op"])+1==r["stage"] and r["stage"]<3]
    transitions=Counter()
    for r in init:
        p=last[r["batch"],r["op"]]
        transitions[reason(r)+" to "+reason(p)]+=1
    runs={}
    for a in end[0]["runs"]:
        events=Counter()
        for r in end:
            v=r["runs"][a]
            n=delivery(v["reply"])
            assert n==v["number"]
            if v["values"] is None:
                k="invalid_call"
            elif n is None:
                k="invalid_response"
            elif n!=sum(v["values"]):
                k="wrong_sum"
            elif r["choice"]!=r["op"]:
                k="wrong_tool_right_sum"
            else:
                k="selected_right_sum"
            events[k]+=1
        runs[a]=events
    return dict(all=diagnostic(rows),stages={str(s):diagnostic([r for r in rows if r["stage"]==s])
                for s in range(1,4)},retention=transitions,final_delivery=runs)


if __name__=="__main__":
    rows=list(map(json.loads,(ROOT/"recorded"/"decisions.jsonl").read_text().splitlines()))
    print(json.dumps(summary(rows),indent=2))
