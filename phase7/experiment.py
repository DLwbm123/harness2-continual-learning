"""Shared routing and paired counterfactual evidence for selecting persistent actions."""
import importlib.util
import itertools
import json
import random
import re
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
prior = HERE.parent / ("phase5" if (HERE.parent/"phase5").is_dir() else "trial05")
spec = importlib.util.spec_from_file_location("chooser", prior/"experiment.py")
chooser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chooser)
base = chooser.base
QUERIES = json.loads((HERE/"queries.json").read_text())
ARMS = ("original","description","random","contrast")


def nearby(action, domain, rng):
    options = [action]
    dims = [["sum","abs_sum","count","max","mean"],["*",*base.DOMAINS[domain][1]],["any","positive","negative"]]
    for i,values in enumerate(dims):
        for v in values:
            if action[i]!=v:
                alt = action.copy()
                alt[i] = v
                options.append(alt)
    rng.shuffle(options)
    return options


def outputs(program, options, rows):
    return [base.apply(dict(program,default=a),"",rows) for a in options]


def probes(events,domain,opts,rng):
    program = base.empty(domain)
    col, statuses, _ = base.DOMAINS[domain]
    pool = []
    for k in range(32):
        rows = rng.sample(events[k%4]["rows"],3)
        other = [r.copy() for r in rows]
        if k%4==0:
            other.pop()
        elif k%4==1:
            other[0][col] *= 3
        elif k%4==2:
            other[0]["status"] = rng.choice([s for s in statuses if s!=other[0]["status"]])
        else:
            other.append(other[0].copy())
        before, after = outputs(program,opts,rows), outputs(program,opts,other)
        sig = list(zip(before,after))
        separated = {(i,j) for i,j in itertools.combinations(range(len(opts)),2) if sig[i]!=sig[j]}
        pool.append((dict(before=rows,after=other,outputs_in_option_order=sig),separated))
    remaining = list(range(len(pool)))
    covered = set()
    chosen = []
    for _ in range(2):
        i = max(remaining,key=lambda j:len(pool[j][1]-covered))
        remaining.remove(i)
        covered.update(pool[i][1])
        chosen.append(i)
    return {a:[pool[i][0] for i in ids] for a,ids in
            (("description",[]),("random",rng.sample(range(32),2)),("contrast",chosen))}


def edit(path, reqs, opts, evidence, original):
    if path.exists():
        return base.get(path)
    prompt = ("Select the executable action that implements the shared intent of these requests. An action is "
              "[reduction, status filter, sign filter]; * means all statuses. abs_sum adds magnitudes. "
              "Optional pairs of hypothetical tables show each option's outputs before and after the change, "
              "in the listed option order. The outputs are predictions, not answer keys. "
              "Return only the 1-based integer option number.\n"+
              json.dumps(dict(requests=reqs,options=opts,probes=evidence),separators=(",",":")))
    payload = dict(model="worker",messages=[dict(role="user",content=prompt)],temperature=0,seed=731,max_tokens=16)
    req = urllib.request.Request("http://127.0.0.1:18741/v1/chat/completions",data=json.dumps(payload).encode(),
                                 headers={"Content-Type":"application/json"})
    for attempt in range(3):
        try:
            with base.OPENER.open(req,timeout=120) as res:
                reply=json.load(res)
            break
        except OSError:
            if attempt==2: raise
            time.sleep(2)
    text = reply["choices"][0]["message"]["content"].strip()
    valid = bool(re.fullmatch(r"[0-9]+",text)) and 1<=int(text)<=len(opts)
    record = dict(action=opts[int(text)-1] if valid else original, valid=valid, reply=text,usage=reply["usage"])
    base.save(path,record)
    return record


def stream(domain,seq,cache):
    folder=base.ROOT/domain/str(seq)
    if (folder/"rows.json").exists():
        return
    bank=[]
    rows=[]
    for stage in range(5):
        if stage:
            update=chooser.updates[domain,seq,stage]
            if update["diag"]["valid"]:
                task=update["task"]
                train=chooser.examples[domain][task][:4]
                original=update["proposal"]["parsed"]["action"]
                events=base.cases(domain,seq,task,"adapt",4)
                rng=random.Random(f"probe-v1/{domain}/{seq}/{stage}")
                opts=nearby(original,domain,rng)
                sets=probes(events,domain,opts,rng)
                actions={"original":original}
                for a in ARMS[1:]:
                    actions[a]=edit(folder/f"s{stage}"/(a+".json"),train,opts,sets[a],original)["action"]
                bank.insert(0,dict(examples=train,actions=actions))
                base.save(folder/f"s{stage}"/"entry.json",dict(options=opts,actions=actions,task=task))
        for task,phrases in enumerate(QUERIES[domain]):
            for i,(event,phrase) in enumerate(zip(base.cases(domain,seq+500,task,"fresh7",2),phrases)):
                event["request"]=phrase
                index,valid=chooser.select(phrase,bank,cache)
                default=base.empty(domain)
                expected=base.objective(domain,task,event)
                for a in ARMS:
                    action=bank[index-1]["actions"][a] if index else default["default"]
                    value=base.answer(dict(default,default=action),event)
                    rows.append(dict(stage=stage,task=task,phrase=i,arm=a,index=index,route_valid=valid,
                                     action=action,value=value,correct=value==expected,exact=action==base.target(domain,task)))
    base.save(folder/"rows.json",rows)
    print(domain,seq,flush=True)


if __name__=="__main__":
    p=base.ROOT/"calls.jsonl"
    cache={v["prompt"]:v["reply"] for v in map(json.loads,p.read_text().splitlines())} if p.exists() else {}
    for seq in range(80,88):
        for domain in QUERIES:
            stream(domain,seq,cache)
    base.save(base.ROOT/"complete.json",dict(streams=24))
