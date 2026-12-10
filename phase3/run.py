"""Resumable frozen-protocol sequential harness experiment. Run from an empty output root."""
import itertools
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from runtime import apply
from tasks import DOMAINS, cases, target

ROOT = Path(sys.argv[1]).resolve()
ROOT.mkdir(exist_ok=True, parents=True)
ARMS = ("frozen","latest","reject","raw","scoped","global")
ACTIVE = ("scoped","global","latest")
ORDERS = [(0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)]
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def save(path,data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=1))
    temp.replace(path)

def get(path):
    return json.loads(path.read_text())

def ask(path,prompt,seed):
    if path.exists():
        return get(path)["parsed"]
    payload={"model":"worker","messages":[{"role":"user","content":prompt}],"temperature":0.4,
             "top_p":0.95,"seed":seed,"max_tokens":900}
    request=urllib.request.Request("http://127.0.0.1:18741/v1/chat/completions",
           data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    for attempt in range(3):
        try:
            with OPENER.open(request,timeout=150) as res:
                response=json.load(res)
            break
        except (OSError,TimeoutError,urllib.error.URLError):
            if attempt==2: raise
            time.sleep(3)
    text=response["choices"][0]["message"]["content"].strip()
    stripped=re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$","",text.strip())
    try: parsed=json.loads(stripped)
    except ValueError: parsed=None
    save(path,dict(prompt=prompt,reply=text,parsed=parsed,usage=response.get("usage")))
    return parsed

def empty(domain):
    return {"column":DOMAINS[domain][0],"default":["sum","*","positive" if domain=="ledger" else "any"],"rules":[]}

def valid(rule,domain):
    if not isinstance(rule,dict):return False
    a,w=rule.get("action"),rule.get("when")
    return (isinstance(a,list) and len(a)==3 and a[0] in ["count","sum","abs_sum","max","mean"]
            and a[1] in ["*",*DOMAINS[domain][1]] and a[2] in ["positive","negative","any"]
            and isinstance(w,list) and 0<len(w)<=24 and all(isinstance(c,list) and 0<len(c)<=4
            and all(isinstance(t,str) and 0<len(t.strip())<=70 and t==t.lower() for t in c) for c in w))

def prepend(old,rule):
    return dict(old,rules=[rule,*old["rules"]])

def answer(program,event):
    return apply(program,event["request"],event["rows"])

def changed(x,y,events):
    return [e for e in events if answer(x,e)!=answer(y,e)]

def compact(events):
    return [{"request":e["request"],"rows":e["rows"]} for e in events]

def objective(domain,task,e):
    # Held-out evaluator; operates separately from the deployed interpreter.
    op,status,sign=target(domain,task)
    vals=[int(r[DOMAINS[domain][0]]) for r in e["rows"] if status=="*" or r["status"]==status]
    if sign=="positive": vals=[x for x in vals if x>0]
    if sign=="negative": vals=[x for x in vals if x<0]
    if op=="mean": value=Decimal(sum(vals))/Decimal(len(vals)) if vals else Decimal(0)
    elif op=="count": value=Decimal(len(vals))
    elif op=="max": value=Decimal(max(vals,default=0))
    elif op=="abs_sum": value=Decimal(sum(abs(x) for x in vals))
    else: value=Decimal(sum(vals))
    return format(value.quantize(Decimal(".01"),rounding=ROUND_HALF_UP),".2f")

def schema(domain):
    return ('Emit one JSON object only. One rule takes two fields: when and action. Shape example for a '
        'different task: {"when":[["urgent"],["highest","priority"]],'
        '"action":["sum","*","any"]}. A rule matches if any clause has all lower-case literal substrings '
        'in the request. Earlier rules win. Use short discriminating stems and synonyms. Use 1 to 24 alternative clauses; each clause MUST have 1 to 4 nonempty lowercase fragments, each at most 70 characters. Synonyms belong in separate single-fragment clauses. Never copy literal placeholders. '
        'An action has [reduction, status filter, sign filter]. Reductions: sum, abs_sum, count, max, mean. '
        'Status filter: * or '+", ".join(DOMAINS[domain][1])+'. Sign: any, positive, negative. '
        'No task IDs or external answer keys. Input numeric field '+DOMAINS[domain][0]+'. ')

def row_stats(program,events):
    return [answer(program,e) for e in events]

def acquire(folder,domain,seq,stage,states,events,history):
    seed=5000+seq*40+stage*3+list(DOMAINS).index(domain)*800
    intro=schema(domain)
    examples=json.dumps(compact(events))
    proposal=ask(folder/"proposal.json",intro+"Propose one rule implementing these related requests. "
                 "Generalize to unseen phrasing without matching unrelated requests. Examples: "+examples,seed)
    is_valid=valid(proposal,domain)
    nexts=deepcopy(states)
    diagnostics={"proposal_valid":is_valid}
    if not is_valid:return nexts,diagnostics
    plain=dict(empty(domain),default=proposal["action"])
    nexts["latest"]=plain
    if not changed(states["reject"],plain,history):
        nexts["reject"]=plain
    nexts["raw"]=prepend(states["raw"],proposal)
    old=states["scoped"]
    try_rule=prepend(old,proposal)
    old_conflicts=changed(old,try_rule,history)
    new_misses=changed(plain,try_rule,events)
    diagnostics.update(old_conflicts=len(old_conflicts), new_misses=len(new_misses),repair=False,accepted=False)
    if old_conflicts or new_misses:
        prompt=(intro+"Repair ONLY the scope (when) of the proposed rule. Keep its action. At runtime there is "
                "no replay or task ID. Preserve prior behavior on historical counterexamples, and apply the action "
                "on current examples. Return one rule. "+json.dumps({"rule":proposal,
                "current": [e["request"] for e in events],
                "counterexamples":[{"request":e["request"],"prior":answer(old,e),"after":answer(try_rule,e)} for e in old_conflicts],
                "missed_current":[e["request"] for e in new_misses]}))
        fixed=ask(folder/"repair.json",prompt,seed+1)
        diagnostics["repair"]=True
        if valid(fixed,domain) and fixed["action"]==proposal["action"]:
            try_rule=prepend(old,fixed)
    if not changed(old,try_rule,history) and not changed(plain,try_rule,events):
        nexts["scoped"]=try_rule
        diagnostics["accepted"]=True
    old=states["global"]
    new=ask(folder/"global.json",intro+"Rewrite the complete backward-compatible rule list. Keep the existing default. "
            "You may retain, change, reorder or delete old rules. Place specific rules first. Return JSON with only "
            'a "rules" array (at most 8 rules). Use the new candidate and preserve prior behavior when appropriate. '
            +json.dumps({"previous":old,"candidate":proposal,"current_examples":compact(events),
            "historical_examples":[dict(e,prior_output=answer(old,e)) for e in history]}),seed+2)
    if isinstance(new,dict) and isinstance(new.get("rules"),list) and len(new["rules"])<=8 and all(valid(r,domain) for r in new["rules"]):
        nexts["global"]=dict(old,rules=new["rules"])
        diagnostics["global_valid"]=True
    else:diagnostics["global_valid"]=False
    return nexts,diagnostics

def stream(domain,seq):
    folder=ROOT/domain/str(seq)
    # Two independent draws per balanced order. Domains and orders are interleaved.
    order=ORDERS[seq%4]
    states={a:empty(domain) for a in ARMS}
    history=[]
    for t in range(5):
        dest=folder/f"s{t}"/"states.json"
        if dest.exists(): states=get(dest)
        else:
            if t:
                events=cases(domain,seq,order[t-1],"adapt",4)
                states,diag=acquire(dest.parent,domain,seq,t,states,events,history)
                save(dest.parent/"diag.json",diag)
            save(dest,states)
        if t:history.extend(cases(domain,seq,order[t-1],"adapt",4))
    # No query scores enter any of the updating processes.
    matrix=[]
    for t in range(5):
        snap=get(folder/f"s{t}"/"states.json")
        for j in range(4):
            queries=cases(domain,seq,j,"heldout",12)
            for arm in ARMS:
                count=sum(answer(snap[arm],e)==objective(domain,j,e) for e in queries)
                matrix.append(dict(stage=t,task=j,arm=arm,correct=count,n=len(queries)))
    save(folder/"matrix.json",matrix)
    return order

def agent_sample(domain,seq,order):
    from agent_eval import execute
    folder=ROOT/domain/str(seq)
    states=get(folder/"s4"/"states.json")
    for j in order:
        q=cases(domain,seq,j,"agent",1)[0]
        arms=list(ACTIVE)
        random.Random(f"order:{seq}:{domain}:{j}").shuffle(arms)
        for arm in arms:
            dest=folder/"agent"/f"{j}-{arm}"
            if (dest/"outcome.json").exists():continue
            result=execute(dest,states[arm],q)
            expected="Total: "+objective(domain,j,q)
            result["correct"]=result["answer"]==expected and result["exit"]==0 and not result["modified"]
            result.update(expected=expected,arm=arm,task=j)
            save(dest/"outcome.json",result)

def main():
    jobs=[(domain,seq) for seq in range(8) for domain in DOMAINS]
    # Complete primary matrices before the slower end-to-end sample.
    for domain,seq in jobs:
        stream(domain,seq)
        print("matrix",domain,seq,flush=True)
    for domain,seq in jobs:
        agent_sample(domain,seq,ORDERS[seq%4])
        print("agent",domain,seq,flush=True)
    save(ROOT/"complete.json",{"sequences":len(jobs),"agents":len(jobs)*12})

if __name__=="__main__":main()
